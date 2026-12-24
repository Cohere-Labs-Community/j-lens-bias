"""Statistics: Wilson intervals, cluster bootstrap, cluster sign-flip and permutation tests, Holm.

Items from one BBQ template are not independent, so resampling and sign flips act on
template clusters, not on prompts.
"""

from __future__ import annotations

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _cluster_sums(values: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq))
    return sums, counts


def cluster_bootstrap(values, clusters, n_boot: int = 1000, seed: int = 0,
                      equal_clusters: bool = False) -> tuple[float, float, float]:
    """Mean of `values` with a 95% interval from resampling clusters with replacement.

    With `equal_clusters`, the statistic is the mean of cluster means, so every template
    counts equally however many items it has.
    """
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    sums, counts = _cluster_sums(values, clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    if equal_clusters:
        means = sums / counts
        return float(means.mean()), *(float(x) for x in np.percentile(means[draws].mean(1), [2.5, 97.5]))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def cluster_signflip_p(diffs, clusters, n: int = 10000, seed: int = 0, equal_clusters: bool = False) -> float:
    """Two-sided p-value that paired differences average to zero, flipping whole clusters' signs."""
    diffs, clusters = np.asarray(diffs, float), np.asarray(clusters)
    sums, counts = _cluster_sums(diffs, clusters)
    if equal_clusters:
        sums, counts = sums / counts, np.ones_like(counts)
    obs = abs(sums.sum() / counts.sum())
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(sums)))
    null = np.abs((signs * sums).sum(1) / counts.sum())
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1))


def permutation_p(real: float, null) -> float:
    """One-sided p-value of `real` against a null sample. The smallest possible is 1/(n+1)."""
    null = np.asarray(null, float)
    return float((1 + (null >= real - 1e-12).sum()) / (len(null) + 1))


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    out = np.empty(m)
    out[order] = adj
    return out
