"""Intrinsic dimension (2NN) and PCA spectrum."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA


def compute_twonn(data: np.ndarray) -> float:
    """Estimate the intrinsic dimension from the two nearest neighbours of every point (2NN)."""
    distances = cdist(data, data)
    distances[distances == 0] = np.inf  # an image is not its own neighbour, and copies are ignored
    nearest = np.partition(distances, 1, axis=1)[:, :2]
    n = len(nearest)
    mu = np.zeros(n)
    usable = np.isfinite(nearest[:, 1])
    mu[usable] = nearest[usable, 1] / nearest[usable, 0]

    sorted_mu = np.sort(mu)
    sorted_mu = np.maximum(sorted_mu, 1e-10)
    empirical_cdf = np.arange(1, n + 1) / n
    valid = empirical_cdf < 0.9999
    sorted_mu = sorted_mu[valid]
    empirical_cdf = empirical_cdf[valid]
    x = np.log(sorted_mu)
    y = -np.log(1 - empirical_cdf + 1e-10)
    return float(np.sum(x * y) / np.sum(x**2))


def compute_pca_dimension(
    data: np.ndarray, variance_threshold: float = 0.9
) -> tuple[int, np.ndarray]:
    """Return components required to retain the requested variance."""
    pca = PCA()
    pca.fit(data)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    pca_dim = np.searchsorted(cumulative_variance, variance_threshold) + 1
    return int(pca_dim), pca.explained_variance_
