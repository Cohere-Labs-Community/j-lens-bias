"""Single-pass @torch.no_grad() primal-linearization lens fitter for J, R, and J++ (§6.2-6.3).

Implements Interface #2 (LensAdapter) without depending on safety-research/jpp_lens:
  - Ordinary J-Lens: exact linear backward Jacobian transport from z_L to final h_T.
  - R-Lens: RelP half-rule / frozen-RMS / frozen-gate backward transport.
  - J++ Lens: 8-cluster activation k-means over the EXACT SAME primal-linearization pass
    as R-Lens + learned signed weights fit on a strictly disjoint latent-answer split.
  - Batched cotangent sweeps (K=64..256) with optional 4-chip dist.all_reduce sharding hook.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from causal_lenses.infrastructure.manifest import file_sha256, object_sha256
from causal_lenses.infrastructure.torchtpu_runtime import (
    DEFAULT_MOE_K_CHUNK,
    RuntimeGuardError,
)
from causal_lenses.lenses.base import (
    DEFAULT_OPTION_L4_LENS_FITTING_CONFIG,
    LensAdapter,
    LensFamily,
    LensFittingConfig,
    LensSpec,
)
from causal_lenses.lenses.primal_vjp import PrimalLinearizationEngine
from causal_lenses.models.adapters import BaseTorchModelAdapter


@dataclass(frozen=True)
class ActivationKMeansModel:
    """Deterministic activation k-means model for J++ statistical clusters (distinct from MoE)."""

    n_clusters: int
    cluster_names: tuple[str, ...]
    centroids: np.ndarray  # [C, d_proj]
    pca_mean: np.ndarray  # [d_in]
    pca_components: np.ndarray | None  # [d_proj, d_in] or None
    train_assignments: np.ndarray  # [N]
    cluster_counts: tuple[int, ...]

    def project(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        centered = arr - self.pca_mean
        if self.pca_components is None:
            return centered
        return centered @ self.pca_components.T

    def predict(self, x: np.ndarray) -> np.ndarray:
        proj = self.project(x)
        # Squared Euclidean distances [N, C]
        dists = np.sum((proj[:, None, :] - self.centroids[None, :, :]) ** 2, axis=-1)
        return np.argmin(dists, axis=-1).astype(np.int64)


def fit_activation_kmeans(
    activations: np.ndarray,
    *,
    n_clusters: int = 8,
    pca_dim: int = 64,
    seed: int = 0,
    max_iter: int = 50,
) -> ActivationKMeansModel:
    """Fit deterministic k-means++ over source activations with optional PCA projection."""
    x = np.asarray(activations, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty activations, got shape {x.shape}")
    n_samples, d_in = x.shape
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
    if n_samples < n_clusters:
        raise ValueError(
            f"Need at least n_clusters={n_clusters} activation samples, got {n_samples}"
        )

    mean = np.mean(x, axis=0)
    centered = x - mean
    use_pca = pca_dim is not None and d_in > pca_dim and n_samples >= pca_dim
    if use_pca:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        comps = vt[:pca_dim]
        proj = centered @ comps.T
    else:
        comps = None
        proj = centered

    rng = np.random.default_rng(seed)
    # Deterministic k-means++ seeding
    chosen_idx = [int(rng.integers(0, n_samples))]
    for _ in range(1, n_clusters):
        c_mat = proj[chosen_idx]
        min_d2 = np.min(np.sum((proj[:, None, :] - c_mat[None, :, :]) ** 2, axis=-1), axis=1)
        total = float(np.sum(min_d2))
        if total <= 1e-18:
            remaining = [i for i in range(n_samples) if i not in chosen_idx]
            chosen_idx.append(int(remaining[0]))
        else:
            probs = min_d2 / total
            chosen_idx.append(int(rng.choice(n_samples, p=probs)))
    centroids = proj[chosen_idx].copy()

    labels = np.zeros(n_samples, dtype=np.int64)
    for _ in range(max_iter):
        dists = np.sum((proj[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dists, axis=-1).astype(np.int64)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for c in range(n_clusters):
            mask = labels == c
            if np.any(mask):
                centroids[c] = np.mean(proj[mask], axis=0)
            else:
                # Re-seed empty cluster at point farthest from its assigned centroid
                assigned_d2 = dists[np.arange(n_samples), labels]
                farthest = int(np.argmax(assigned_d2))
                centroids[c] = proj[farthest]
                labels[farthest] = c

    counts = tuple(int(np.sum(labels == c)) for c in range(n_clusters))
    names = tuple(f"jpp_cluster_{c}" for c in range(n_clusters))
    return ActivationKMeansModel(
        n_clusters=n_clusters,
        cluster_names=names,
        centroids=centroids,
        pca_mean=mean,
        pca_components=comps,
        train_assignments=labels,
        cluster_counts=counts,
    )


@dataclass(frozen=True)
class SinglePassRJppResult:
    """Combined output of single-pass RelP R-Lens + J++ 8-cluster fitting."""

    model_id: str
    layers: tuple[int, ...]
    target_endpoint: str
    r_lenses: dict[int, np.ndarray]  # [d_out, d_in]
    jpp_cluster_maps: dict[int, np.ndarray]  # [C, d_out, d_in]
    jpp_cluster_models: dict[int, ActivationKMeansModel]
    jpp_uniform_lenses: dict[int, np.ndarray]  # [d_out, d_in] (uniform cluster comparator)
    jpp_signed_weights: dict[int, np.ndarray]  # [C] (learned signed weights on disjoint split)
    jpp_lenses: dict[int, np.ndarray]  # [d_out, d_in] = sum_k alpha_{L,k} R_{L,k}
    n_fit_docs: int
    n_fit_positions: int
    n_val_samples: int
    primal_passes_executed: int
    vjp_sweeps_executed: int
    cotangent_chunk_size: int
    fit_corpus_sha256: str
    val_split_sha256: str
    peak_retained_primal_caches: int = 1


@dataclass(frozen=True)
class SinglePassJResult:
    """Output of exact primal-linearization J-Lens fitting."""

    model_id: str
    layers: tuple[int, ...]
    target_endpoint: str
    j_lenses: dict[int, np.ndarray]  # [d_out, d_in]
    n_fit_docs: int
    n_fit_positions: int
    primal_passes_executed: int
    vjp_sweeps_executed: int
    cotangent_chunk_size: int
    fit_corpus_sha256: str


def _default_reduce_sum(
    tensor: torch.Tensor,
    *,
    world_size: int,
    all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    if all_reduce_fn is not None:
        return all_reduce_fn(tensor)
    if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        out = tensor.clone()
        torch.distributed.all_reduce(out)
        return out
    return tensor


class PrimalLinearizationLensFitter(LensAdapter):
    """Concrete Interface #2 (LensAdapter) powered by @torch.no_grad() primal-linearization VJP.

    Supports J-Lens, R-Lens, and single-pass R + J++ fitting with [d_out, d_in] orientation,
    batched cotangent sweeps (K=64..256), and optional 4-chip distributed reduction hooks.
    """

    def __init__(
        self,
        adapter: BaseTorchModelAdapter,
        *,
        layer: int,
        family: LensFamily = LensFamily.R,
        target_endpoint: str = "final",
        cotangent_chunk_size: int = 64,
        moe_k_chunk: int = DEFAULT_MOE_K_CHUNK,
        relp_beta: float = 0.5,
        include_final_norm: bool = True,
        rank: int = 0,
        world_size: int = 1,
        all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        all_gather_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        tp_all_reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        fitting_config: LensFittingConfig | None = None,
    ) -> None:
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank}, world_size={world_size}")
        tp_worlds = {
            int(getattr(exp, "world", 1))
            for ly in adapter.layers
            for exp in (
                getattr(getattr(ly, "mlp", None), "experts", None),
                getattr(ly, "experts", None),
            )
            if exp is not None
        }
        max_tp_world = max(tp_worlds, default=1)
        if world_size > 1 and max_tp_world > 1:
            raise ValueError(
                f"Cannot combine DP prompt sharding (world_size={world_size}) with "
                f"TP-sharded ParallelExperts (experts.world={max_tp_world}): TP ranks "
                "must cooperate on identical prompts (set world_size=1 for MoE-TP4)."
            )
        cfg = (
            fitting_config if fitting_config is not None else DEFAULT_OPTION_L4_LENS_FITTING_CONFIG
        )
        has_bf16_param = any(
            p.is_floating_point() and p.dtype == torch.bfloat16 for p in adapter.model.parameters()
        )
        if not cfg.allow_bf16_tp4 and (adapter.dtype == torch.bfloat16 or has_bf16_param):
            raise RuntimeGuardError(
                "LensFittingConfig sets allow_bf16_tp4=False, refusing bfloat16 adapter "
                f"for {adapter.model_spec.model_id}."
            )
        self.adapter = adapter
        self.fitting_config: LensFittingConfig = cfg
        self.layer = int(layer)
        self.family = family
        self.target_endpoint = target_endpoint
        self.cotangent_chunk_size = int(cotangent_chunk_size)
        self.moe_k_chunk = int(moe_k_chunk)
        self.relp_beta = float(relp_beta)
        self.include_final_norm = bool(include_final_norm)
        self.rank = int(rank)
        self.world_size = int(world_size)
        # DP corpus reduction & activation gather (distinct from layer-level TP expert reduction)
        self.all_reduce_fn = all_reduce_fn
        self.all_gather_fn = all_gather_fn
        self.tp_all_reduce_fn = tp_all_reduce_fn

        self.engine = PrimalLinearizationEngine(
            adapter,
            cotangent_chunk_size=cotangent_chunk_size,
            moe_k_chunk=moe_k_chunk,
            relp_beta=relp_beta,
            tp_all_reduce_fn=tp_all_reduce_fn,
        )
        self._matrix: np.ndarray | None = None
        self._spec = LensSpec(
            family=family,
            model_id=adapter.model_spec.model_id,
            layer=self.layer,
            source_site=adapter.model_spec.site.site_name,
            target_endpoint=target_endpoint,
            revision=adapter.model_spec.pinned_revision,
            fitting_corpus_sha256="UNFITTED",
            supervised=(family == LensFamily.JPP),
            is_pretrained_asset=False,
        )

    @property
    def lens_spec(self) -> LensSpec:
        return self._spec

    @property
    def matrix(self) -> np.ndarray:
        if self._matrix is None:
            raise RuntimeError("Lens matrix not yet fitted or loaded.")
        return self._matrix

    def set_matrix(self, matrix: np.ndarray, *, spec: LensSpec | None = None) -> None:
        arr = np.asarray(matrix, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Lens matrix must be 2D [d_out, d_in], got shape {arr.shape}")
        self._matrix = arr
        if spec is not None:
            self._spec = spec

    def load(self, path_or_revision: str) -> None:
        """Load a validated local .pt or .npz lens artifact with SHA-256 attestation."""
        p = Path(path_or_revision)
        if not p.is_file():
            raise FileNotFoundError(f"Lens artifact not found: {p}")
        digest = file_sha256(p)
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                key = f"L{self.layer}" if f"L{self.layer}" in z.files else "J"
                mat = np.asarray(z[key], dtype=np.float64)
        else:
            obj = torch.load(p, map_location="cpu", weights_only=True)
            if isinstance(obj, dict):
                container = obj.get("J", obj.get("jacobians", obj))
                if isinstance(container, dict):
                    raw = (
                        container[self.layer]
                        if self.layer in container
                        else container[str(self.layer)]
                    )
                else:
                    raw = container[self.layer]
            else:
                raw = obj[self.layer]
            mat = raw.detach().float().cpu().numpy().astype(np.float64)
        self._matrix = mat
        self._spec = LensSpec(
            family=self.family,
            model_id=self.adapter.model_spec.model_id,
            layer=self.layer,
            source_site=self.adapter.model_spec.site.site_name,
            target_endpoint=self.target_endpoint,
            revision=self.adapter.model_spec.pinned_revision,
            fitting_corpus_sha256=self._spec.fitting_corpus_sha256,
            supervised=(self.family == LensFamily.JPP),
            is_pretrained_asset=True,
            asset_sha256=digest,
        )

    def _prepare_fit_prompts(
        self,
        fit_prompts: Sequence[tuple[str, Sequence[int]]],
    ) -> list[tuple[str, list[int]]]:
        """Apply self.fitting_config n_docs cap and seq_len truncation deterministically."""
        if not fit_prompts:
            raise ValueError("fit_prompts must be non-empty")
        capped = list(fit_prompts)[: self.fitting_config.n_docs]
        prepared: list[tuple[str, list[int]]] = []
        for doc_id, toks in capped:
            clipped = [int(t) for t in list(toks)[: self.fitting_config.seq_len]]
            if not clipped:
                raise ValueError(
                    f"fit_prompts document {doc_id!r} has zero tokens after seq_len truncation"
                )
            prepared.append((str(doc_id), clipped))
        return prepared

    def _resolve_doc_positions(
        self,
        seq_len: int,
        *,
        positions_per_doc: Sequence[int] | None,
        source_position: int | None,
    ) -> list[tuple[int, int]]:
        """Resolve (readout_pos, source_pos) pairs using self.fitting_config by default."""
        if positions_per_doc is None:
            raw_positions: Sequence[int] = self.fitting_config.valid_positions(seq_len)
        else:
            raw_positions = list(positions_per_doc)
            if not raw_positions:
                raise ValueError("positions_per_doc must be non-empty")

        pairs: list[tuple[int, int]] = []
        for rp in raw_positions:
            rp_int = int(rp)
            read_p = seq_len + rp_int if rp_int < 0 else rp_int
            if not (0 <= read_p < seq_len):
                raise ValueError(f"readout position {rp} out of range for seq_len={seq_len}")
            if source_position is None:
                src_p = read_p
            else:
                sp_int = int(source_position)
                src_p = seq_len + sp_int if sp_int < 0 else sp_int
                if not (0 <= src_p < seq_len):
                    raise ValueError(
                        f"source position {source_position} out of range for seq_len={seq_len}"
                    )
            pairs.append((read_p, src_p))
        return pairs

    def fit_j_lens(
        self,
        fit_prompts: Sequence[tuple[str, Sequence[int]]],
        *,
        layers: Sequence[int] | None = None,
        positions_per_doc: Sequence[int] | None = None,
        source_position: int | None = None,
    ) -> SinglePassJResult:
        """Fit exact ordinary J-Lens J_L = E[d h_T / d z_L] under @torch.no_grad()."""
        prepared_prompts = self._prepare_fit_prompts(fit_prompts)
        all_pairs = [
            self._resolve_doc_positions(
                len(toks),
                positions_per_doc=positions_per_doc,
                source_position=source_position,
            )
            for _doc_id, toks in prepared_prompts
        ]
        target_layers = tuple(layers if layers is not None else [self.layer])
        corpus_sha = object_sha256(prepared_prompts)

        # Shard prompts across world_size chips cleanly
        local_prompts = prepared_prompts[self.rank :: self.world_size]
        local_pairs = all_pairs[self.rank :: self.world_size]
        d = int(self.adapter.model.lm_head.weight.shape[1])
        sum_j = {
            layer: torch.zeros((d, d), device=self.adapter.device, dtype=torch.float32)
            for layer in target_layers
        }
        local_count = 0
        primal_passes = 0
        vjp_sweeps = 0

        for (_doc_id, tokens), pairs in zip(local_prompts, local_pairs, strict=True):
            cache = self.engine.run_primal(
                tokens,
                target_endpoint=self.target_endpoint,
                include_final_norm=self.include_final_norm,
            )
            primal_passes += 1
            for read_p, src_p in pairs:
                jacs, sweeps = self.engine.compute_full_jacobians_from_cache(
                    cache,
                    readout_position=read_p,
                    source_position=src_p,
                    rules="true",
                    layers=target_layers,
                )
                vjp_sweeps += sweeps
                for layer in target_layers:
                    sum_j[layer] = sum_j[layer] + jacs[layer]
                local_count += 1
            del cache

        count_t = torch.tensor(
            [float(local_count)], device=self.adapter.device, dtype=torch.float32
        )
        total_count = float(
            _default_reduce_sum(
                count_t, world_size=self.world_size, all_reduce_fn=self.all_reduce_fn
            ).item()
        )
        if total_count <= 0.0:
            raise RuntimeError("No positions were accumulated across ranks")

        j_out: dict[int, np.ndarray] = {}
        for layer in target_layers:
            reduced = _default_reduce_sum(
                sum_j[layer], world_size=self.world_size, all_reduce_fn=self.all_reduce_fn
            )
            j_out[layer] = (reduced / total_count).detach().cpu().numpy().astype(np.float64)

        if self.layer in j_out:
            self._matrix = j_out[self.layer]
            self._spec = LensSpec(
                family=LensFamily.J,
                model_id=self.adapter.model_spec.model_id,
                layer=self.layer,
                source_site=self.adapter.model_spec.site.site_name,
                target_endpoint=self.target_endpoint,
                revision=self.adapter.model_spec.pinned_revision,
                fitting_corpus_sha256=corpus_sha,
                supervised=False,
                is_pretrained_asset=False,
            )

        return SinglePassJResult(
            model_id=self.adapter.model_spec.model_id,
            layers=target_layers,
            target_endpoint=self.target_endpoint,
            j_lenses=j_out,
            n_fit_docs=len(prepared_prompts),
            n_fit_positions=int(round(total_count)),
            primal_passes_executed=primal_passes,
            vjp_sweeps_executed=vjp_sweeps,
            cotangent_chunk_size=self.cotangent_chunk_size,
            fit_corpus_sha256=corpus_sha,
        )

    def _collect_local_site_activations(
        self,
        local_prompts: Sequence[tuple[str, Sequence[int]]],
        *,
        target_layers: tuple[int, ...],
        positions_per_doc: Sequence[int] | None,
        source_position: int | None,
    ) -> tuple[dict[int, np.ndarray], list[list[tuple[int, int]]]]:
        """Collect only compact [N_local, d] site activations without retaining caches."""
        acts_by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in target_layers}
        pairs_per_doc: list[list[tuple[int, int]]] = []
        for _doc_id, raw_tokens in local_prompts:
            tokens = [int(t) for t in list(raw_tokens)[: self.fitting_config.seq_len]]
            pairs = self._resolve_doc_positions(
                len(tokens),
                positions_per_doc=positions_per_doc,
                source_position=source_position,
            )
            pairs_per_doc.append(pairs)
            cache = self.engine.run_primal(
                tokens,
                target_endpoint=self.target_endpoint,
                include_final_norm=self.include_final_norm,
            )
            for layer in target_layers:
                write_z_seq = (
                    cache.write_z_by_layer[layer].detach().cpu().numpy().astype(np.float64)
                )
                for _rp, sp in pairs:
                    acts_by_layer[layer].append(write_z_seq[sp])
            del cache
        return (
            {
                layer: (np.vstack(vecs) if vecs else np.zeros((0, 0), dtype=np.float64))
                for layer, vecs in acts_by_layer.items()
            },
            pairs_per_doc,
        )

    def fit_r_and_jpp_single_pass(
        self,
        fit_prompts: Sequence[tuple[str, Sequence[int]]],
        *,
        latent_answer_val_split: Sequence[Mapping[str, Any]],
        layers: Sequence[int] | None = None,
        n_clusters: int = 8,
        pca_dim: int = 64,
        kmeans_seed: int = 0,
        ridge_lambda: float = 1e-2,
        positions_per_doc: Sequence[int] | None = None,
        source_position: int | None = None,
        all_gather_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        shared_cluster_models: Mapping[int, ActivationKMeansModel] | None = None,
    ) -> SinglePassRJppResult:
        """Fit BOTH R-Lens AND J++ (8 clusters + learned signed weights) in ONE streaming pass.

        Memory-bounded O(1) cache retention: releases each prompt's PrimalLinearizationCache
        immediately after its batched-cotangent RelP VJP sweep. For distributed world_size > 1,
        gathers global activations via all_gather_fn (or accepts shared_cluster_models) before
        fitting ONE shared clustering model so cluster indices match across all ranks.
        """
        if not fit_prompts:
            raise ValueError("fit_prompts must be non-empty")
        if not latent_answer_val_split:
            raise ValueError("latent_answer_val_split must be non-empty for J++ signed weights")

        fit_doc_ids = {doc_id for doc_id, _ in fit_prompts}
        val_doc_ids = {str(item["doc_id"]) for item in latent_answer_val_split}
        overlap = fit_doc_ids & val_doc_ids
        if overlap:
            raise ValueError(
                f"Disjointness violation: latent_answer_val_split overlaps fit_prompts on "
                f"doc_ids={sorted(overlap)} "
                "(§6.2/§6.3 requires strictly disjoint validation split)."
            )

        prepared_prompts = self._prepare_fit_prompts(fit_prompts)
        for _doc_id, toks in prepared_prompts:
            self._resolve_doc_positions(
                len(toks),
                positions_per_doc=positions_per_doc,
                source_position=source_position,
            )

        target_layers = tuple(layers if layers is not None else [self.layer])
        fit_sha = object_sha256(prepared_prompts)
        val_sha = object_sha256(
            [(str(item["doc_id"]), list(item["tokens"])) for item in latent_answer_val_split]
        )

        local_prompts = prepared_prompts[self.rank :: self.world_size]
        d = int(self.adapter.model.lm_head.weight.shape[1])
        gather_fn = all_gather_fn if all_gather_fn is not None else self.all_gather_fn

        # Step 1: Collect compact [N_local, d] site activations (ZERO retained primal caches)
        local_acts_by_layer, pairs_per_doc = self._collect_local_site_activations(
            local_prompts,
            target_layers=target_layers,
            positions_per_doc=positions_per_doc,
            source_position=source_position,
        )

        # Step 2: Fit or validate ONE shared global 8-cluster PCA+k-means model across all ranks
        cluster_models: dict[int, ActivationKMeansModel] = {}
        local_assignments: dict[int, np.ndarray] = {}
        if shared_cluster_models is not None:
            for layer in target_layers:
                if layer not in shared_cluster_models:
                    raise ValueError(f"shared_cluster_models missing layer={layer}")
                cm = shared_cluster_models[layer]
                cluster_models[layer] = cm
                local_mat = local_acts_by_layer[layer]
                local_assignments[layer] = (
                    cm.predict(local_mat) if local_mat.shape[0] > 0 else np.zeros(0, dtype=np.int64)
                )
        else:
            if self.world_size > 1 and gather_fn is None:
                raise ValueError(
                    "Distributed J++ fitting (world_size > 1) requires all_gather_fn or "
                    "pre-fitted shared_cluster_models so all ranks reduce identical global "
                    "cluster indices rather than mixing unrelated local clusters."
                )
            for layer in target_layers:
                local_mat = local_acts_by_layer[layer]
                global_mat = gather_fn(local_mat) if gather_fn is not None else local_mat
                cm = fit_activation_kmeans(
                    global_mat,
                    n_clusters=n_clusters,
                    pca_dim=pca_dim,
                    seed=kmeans_seed + layer * 17,
                )
                cluster_models[layer] = cm
                local_assignments[layer] = (
                    cm.predict(local_mat) if local_mat.shape[0] > 0 else np.zeros(0, dtype=np.int64)
                )

        # Step 3: Streaming single-pass primal + batched-cotangent RelP VJP accumulating BOTH
        # global R and per-cluster R_k with peak retained PrimalLinearizationCache count == 1.
        global_sum: dict[int, torch.Tensor] = {
            layer: torch.zeros((d, d), device=self.adapter.device, dtype=torch.float32)
            for layer in target_layers
        }
        cluster_sum: dict[int, torch.Tensor] = {
            layer: torch.zeros((n_clusters, d, d), device=self.adapter.device, dtype=torch.float32)
            for layer in target_layers
        }
        cluster_cnt: dict[int, torch.Tensor] = {
            layer: torch.zeros((n_clusters,), device=self.adapter.device, dtype=torch.float32)
            for layer in target_layers
        }
        primal_passes = 0
        total_local_pos = 0
        vjp_sweeps = 0
        sample_cursor = 0

        for (_doc_id, tokens), pairs in zip(local_prompts, pairs_per_doc, strict=True):
            cache = self.engine.run_primal(
                tokens,
                target_endpoint=self.target_endpoint,
                include_final_norm=self.include_final_norm,
            )
            primal_passes += 1
            for read_p, src_p in pairs:
                jacs_relp, sweeps = self.engine.compute_full_jacobians_from_cache(
                    cache,
                    readout_position=read_p,
                    source_position=src_p,
                    rules="relp",
                    layers=target_layers,
                )
                vjp_sweeps += sweeps
                for layer in target_layers:
                    j_mat = jacs_relp[layer]
                    c_id = int(local_assignments[layer][sample_cursor])
                    global_sum[layer] = global_sum[layer] + j_mat
                    cluster_sum[layer][c_id] = cluster_sum[layer][c_id] + j_mat
                    cluster_cnt[layer][c_id] = cluster_cnt[layer][c_id] + 1.0
                total_local_pos += 1
                sample_cursor += 1
            del cache

        # Optional 4-chip reduction across ranks
        tot_pos_t = torch.tensor(
            [float(total_local_pos)], device=self.adapter.device, dtype=torch.float32
        )
        total_pos = float(
            _default_reduce_sum(
                tot_pos_t, world_size=self.world_size, all_reduce_fn=self.all_reduce_fn
            ).item()
        )
        r_lenses: dict[int, np.ndarray] = {}
        jpp_cluster_maps: dict[int, np.ndarray] = {}
        jpp_uniform_lenses: dict[int, np.ndarray] = {}

        for layer in target_layers:
            red_global = _default_reduce_sum(
                global_sum[layer], world_size=self.world_size, all_reduce_fn=self.all_reduce_fn
            )
            r_mat = (red_global / total_pos).detach().cpu().numpy().astype(np.float64)
            r_lenses[layer] = r_mat

            red_csum = (
                _default_reduce_sum(
                    cluster_sum[layer], world_size=self.world_size, all_reduce_fn=self.all_reduce_fn
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            red_ccnt = (
                _default_reduce_sum(
                    cluster_cnt[layer], world_size=self.world_size, all_reduce_fn=self.all_reduce_fn
                )
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

            c_maps = np.zeros((n_clusters, d, d), dtype=np.float64)
            for c in range(n_clusters):
                if red_ccnt[c] > 0.0:
                    c_maps[c] = red_csum[c] / red_ccnt[c]
                else:
                    c_maps[c] = r_mat
            jpp_cluster_maps[layer] = c_maps
            jpp_uniform_lenses[layer] = np.mean(c_maps, axis=0)

        # Step 4: Fit learned signed weights alpha_{L,k} on strictly disjoint latent-answer split
        w_u = self.adapter.unembedding_matrix(include_final_norm_weight=False)
        val_z_by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in target_layers}
        val_u: list[np.ndarray] = []
        val_y: list[float] = []

        for item in latent_answer_val_split:
            v_tokens = item["tokens"]
            v_cache = self.engine.run_primal(
                v_tokens,
                target_endpoint=self.target_endpoint,
                include_final_norm=self.include_final_norm,
            )
            rp = int(item.get("token_position", -1))
            read_p = v_cache.seq_len + rp if rp < 0 else rp
            h_t = v_cache.final_repr[read_p].detach().cpu().numpy().astype(np.float64)
            if "answer_contrast" in item:
                u_vec = np.asarray(item["answer_contrast"], dtype=np.float64).ravel()
            else:
                pos_tok = int(item["pos_token_id"])
                neg_tok = int(item["neg_token_id"])
                u_vec = w_u[pos_tok] - w_u[neg_tok]
            val_u.append(u_vec)
            val_y.append(float(u_vec @ h_t))
            for layer in target_layers:
                val_z_by_layer[layer].append(
                    v_cache.write_z_by_layer[layer][read_p]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

        y_vec = np.asarray(val_y, dtype=np.float64)
        jpp_signed_weights: dict[int, np.ndarray] = {}
        jpp_lenses: dict[int, np.ndarray] = {}
        for layer in target_layers:
            c_maps = jpp_cluster_maps[layer]
            # Design matrix X_val[m, k] = u_m^T R_{L,k} z_L(x_m)
            x_val = np.zeros((len(val_y), n_clusters), dtype=np.float64)
            for m, (u_m, z_m) in enumerate(zip(val_u, val_z_by_layer[layer], strict=True)):
                for k in range(n_clusters):
                    x_val[m, k] = float(u_m @ (c_maps[k] @ z_m))
            # Signed ridge solve: (X^T X + lambda I) alpha = X^T y (signed weights allowed!)
            gram = x_val.T @ x_val + float(ridge_lambda) * np.eye(n_clusters, dtype=np.float64)
            rhs = x_val.T @ y_vec
            alpha = np.linalg.solve(gram, rhs)
            jpp_signed_weights[layer] = alpha
            jpp_lenses[layer] = np.tensordot(alpha, c_maps, axes=([0], [0]))

        # Update adapter state for self.layer according to self.family
        if self.layer in r_lenses:
            if self.family == LensFamily.JPP:
                self._matrix = jpp_lenses[self.layer]
            else:
                self._matrix = r_lenses[self.layer]
            self._spec = LensSpec(
                family=self.family,
                model_id=self.adapter.model_spec.model_id,
                layer=self.layer,
                source_site=self.adapter.model_spec.site.site_name,
                target_endpoint=self.target_endpoint,
                revision=self.adapter.model_spec.pinned_revision,
                fitting_corpus_sha256=fit_sha,
                supervised=(self.family == LensFamily.JPP),
                is_pretrained_asset=False,
            )

        return SinglePassRJppResult(
            model_id=self.adapter.model_spec.model_id,
            layers=target_layers,
            target_endpoint=self.target_endpoint,
            r_lenses=r_lenses,
            jpp_cluster_maps=jpp_cluster_maps,
            jpp_cluster_models=cluster_models,
            jpp_uniform_lenses=jpp_uniform_lenses,
            jpp_signed_weights=jpp_signed_weights,
            jpp_lenses=jpp_lenses,
            n_fit_docs=len(prepared_prompts),
            n_fit_positions=int(round(total_pos)),
            n_val_samples=len(latent_answer_val_split),
            primal_passes_executed=primal_passes,
            vjp_sweeps_executed=vjp_sweeps,
            cotangent_chunk_size=self.cotangent_chunk_size,
            fit_corpus_sha256=fit_sha,
            val_split_sha256=val_sha,
        )

    def fit(self, corpus_manifest: dict[str, Any]) -> LensSpec:
        """Fit lens according to self.family using corpus_manifest and self.fitting_config."""
        fit_prompts = corpus_manifest["fit_prompts"]
        positions_per_doc = corpus_manifest.get("positions_per_doc")
        source_position = corpus_manifest.get("source_position")
        if self.family == LensFamily.J:
            self.fit_j_lens(
                fit_prompts,
                layers=[self.layer],
                positions_per_doc=positions_per_doc,
                source_position=source_position,
            )
            return self._spec
        if self.family in {LensFamily.R, LensFamily.JPP}:
            val_split = corpus_manifest["latent_answer_val_split"]
            n_clusters = int(corpus_manifest.get("n_clusters", 8))
            self.fit_r_and_jpp_single_pass(
                fit_prompts,
                latent_answer_val_split=val_split,
                layers=[self.layer],
                n_clusters=n_clusters,
                positions_per_doc=positions_per_doc,
                source_position=source_position,
            )
            return self._spec
        raise NotImplementedError(f"fit() unsupported for lens family {self.family!r}")

    def validate_orientation(
        self,
        probe_deltas: np.ndarray,
        reference_outputs: np.ndarray,
        *,
        atol: float = 1e-4,
    ) -> dict[str, float]:
        """Validate [d_out, d_in] matrix orientation (J @ v vs J.T @ v transpose control)."""
        from causal_lenses.lenses.loader import verify_lens_orientation  # noqa: PLC0415

        return verify_lens_orientation(
            self.matrix, probe_deltas, reference_outputs, min_margin=atol
        )

    def project(self, delta_z: np.ndarray, answer_contrast: np.ndarray) -> np.ndarray:
        """Compute local answer-margin projection u^T A_L delta_z (orientation [d_out, d_in])."""
        mat = self.matrix
        dz = np.asarray(delta_z, dtype=np.float64)
        u = np.asarray(answer_contrast, dtype=np.float64).ravel()
        u_a = u @ mat  # [d_in]
        if dz.ndim == 1:
            return np.array(float(u_a @ dz), dtype=np.float64)
        return (dz @ u_a).astype(np.float64)
