"""Distribution-shift metrics preserved from the original implementation.

The expressions in this module intentionally follow the formulas in
``Classification/code.ipynb``.  They are not numerically "improved" here;
changes needed for scientific equivalence must be made against the original
notebook and recorded in the audit.
"""

from __future__ import annotations

import numpy as np


def _matrix_square_root(matrix: np.ndarray) -> np.ndarray:
    """Compute a symmetric PSD matrix square root using NumPy eigendecomposition."""
    symmetric = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(symmetric)
    values = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def compute_distribution_stats(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the sample mean and covariance used by the original notebooks."""
    mu = np.mean(features, axis=0)
    if features.shape[0] > 1:
        sigma = np.cov(features, rowvar=False)
    else:
        sigma = np.eye(features.shape[1])
    return mu, sigma


def compute_fid(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
) -> float:
    """Compute the Gaussian Fréchet distance used as FID in the notebooks."""
    diff = mu1 - mu2
    diff_squared = np.sum(diff**2)
    covmean = _matrix_square_root(_matrix_square_root(sigma1) @ sigma2 @ _matrix_square_root(sigma1))
    return float(diff_squared + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def _rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: float) -> np.ndarray:
    """Compute the RBF kernel matrix exactly as in the source notebook."""
    x_norm = np.sum(x**2, axis=1).reshape(-1, 1)
    y_norm = np.sum(y**2, axis=1).reshape(1, -1)
    dist_sq = x_norm + y_norm - 2 * np.dot(x, y.T)
    return np.exp(-gamma * dist_sq)


def compute_mmd(x: np.ndarray, y: np.ndarray, gamma: float = 1.0) -> float:
    """Compute the biased squared RBF-kernel MMD from the original notebook."""
    n = x.shape[0]
    m = y.shape[0]
    k_xx = _rbf_kernel(x, x, gamma)
    k_yy = _rbf_kernel(y, y, gamma)
    k_xy = _rbf_kernel(x, y, gamma)
    mmd2 = np.sum(k_xx) / (n * n) + np.sum(k_yy) / (m * m) - 2 * np.sum(k_xy) / (n * m)
    return float(mmd2)


def compute_wasserstein_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
) -> float:
    """Compute the 2-Wasserstein distance between Gaussian approximations."""
    if np.array_equal(mu1, mu2) and np.array_equal(sigma1, sigma2):
        return 0.0
    diff = mu1 - mu2
    diff_norm = np.sum(diff**2)
    sqrt_sigma1 = _matrix_square_root(sigma1)
    product = sqrt_sigma1.dot(sigma2).dot(sqrt_sigma1)
    sqrt_product = _matrix_square_root(product)
    trace_term = np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(sqrt_product)
    wass_sq = diff_norm + trace_term
    return float(np.sqrt(wass_sq) if wass_sq > 0 else 0.0)
