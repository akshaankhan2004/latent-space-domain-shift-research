"""Latent-space geometry metrics extracted without changing their formulas."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def l2_normalize_data(
    data: dict[str, tuple[np.ndarray, np.ndarray]], epsilon: float = 1e-12
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Normalize each feature vector in every domain to unit L2 norm."""
    normalized_data = {}
    for domain, (features, labels) in data.items():
        l2_norms = np.linalg.norm(features, axis=1, keepdims=True)
        l2_norms = np.maximum(l2_norms, epsilon)
        normalized_data[domain] = (features / l2_norms, labels)
    return normalized_data


def compute_twonn(data: np.ndarray) -> float:
    """Compute the TWO-NN intrinsic dimension used in the source notebook."""
    data = np.asarray(data)
    n = data.shape[0]
    mu = np.zeros(n)
    for i in range(n):
        distances = np.sqrt(np.sum((data - data[i]) ** 2, axis=1))
        distances = np.sort(distances[distances > 0])
        if len(distances) < 2:
            continue
        r1, r2 = distances[:2]
        mu[i] = r2 / r1

    sorted_mu = np.sort(mu)
    sorted_mu = np.maximum(sorted_mu, 1e-10)
    empirical_cdf = np.arange(1, n + 1) / n
    valid = empirical_cdf < 0.9999
    sorted_mu = sorted_mu[valid]
    empirical_cdf = empirical_cdf[valid]
    x = np.log(sorted_mu)
    y = -np.log(1 - empirical_cdf + 1e-10)
    return float(np.sum(x * y) / np.sum(x**2))


def compute_twonn_intrinsic_dimension(data: np.ndarray, num_samples: int = 50) -> float:
    """Estimate intrinsic dimension using the original random subsampling scheme."""
    data = np.asarray(data)
    n = data.shape[0]
    fractions = [0.5, 0.25, 0.125]
    dimensions = []
    for fraction in fractions:
        sample_size = max(2, int(n * fraction))
        for _ in range(num_samples):
            subset = data[np.random.choice(n, sample_size, replace=False)]
            dimensions.append(compute_twonn(subset))
    return float(np.mean(dimensions))


def compute_pca_dimension(
    data: np.ndarray, variance_threshold: float = 0.9
) -> tuple[int, np.ndarray]:
    """Return components required to retain the requested variance."""
    pca = PCA()
    pca.fit(data)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    pca_dim = np.searchsorted(cumulative_variance, variance_threshold) + 1
    return int(pca_dim), pca.explained_variance_


def compute_knn_indices(x: np.ndarray, k: int) -> np.ndarray:
    """Return each sample's k nearest-neighbour indices, excluding itself."""
    nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(x)
    _, indices = nbrs.kneighbors(x)
    return indices[:, 1:]


def neighborhood_overlap_with_ground_truth(
    x: np.ndarray, y: np.ndarray, k: int
) -> float:
    """Compute average same-label fraction among representation neighbours."""
    indices = compute_knn_indices(x, k)
    overlap_sum = 0.0
    for i in range(x.shape[0]):
        same_label_count = np.sum(y[indices[i]] == y[i])
        overlap_sum += same_label_count / k
    return float(overlap_sum / x.shape[0])

