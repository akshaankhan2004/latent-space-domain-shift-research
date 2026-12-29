"""Mean, covariance, the Fréchet Inception Distance (FID) and the dispersion score."""

from __future__ import annotations

import numpy as np
from sklearn.covariance import ledoit_wolf, ledoit_wolf_shrinkage


def matrix_square_root(matrix: np.ndarray) -> np.ndarray:
    """Compute a symmetric PSD matrix square root using NumPy eigendecomposition."""
    symmetric = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(symmetric)
    values = np.clip(values, 0.0, None)
    return (vectors * np.sqrt(values)) @ vectors.T


def compute_distribution_stats(features: np.ndarray, shrinkage: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and covariance of a set of feature vectors.

    ``shrinkage`` applies the Ledoit-Wolf estimate from the artificial-noise
    notebook, which keeps the covariance usable when a subset has fewer images
    than feature dimensions.
    """
    mu = np.mean(features, axis=0)
    if shrinkage and features.shape[0] > 1:
        sigma = ledoit_wolf(features)[0]
    elif features.shape[0] > 1:
        sigma = np.cov(features, rowvar=False)
    else:
        sigma = np.eye(features.shape[1])
    return mu, sigma


def compute_shrunk_root(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the mean, and the square root and trace of the Ledoit-Wolf covariance.

    The square root comes directly from the few images of a small subset, which is
    much faster than decomposing the full covariance matrix.
    """
    mean = features.mean(0)
    centred = features - mean
    count, dimensions = features.shape
    shrinkage = ledoit_wolf_shrinkage(centred, assume_centered=True)
    floor = shrinkage * (centred**2).sum() / count / dimensions
    _, singular, directions = np.linalg.svd(centred, full_matrices=False)
    variance = (1 - shrinkage) * singular**2 / count
    root = (directions.T * (np.sqrt(variance + floor) - np.sqrt(floor))) @ directions
    root[np.diag_indices(dimensions)] += np.sqrt(floor)
    return mean, root, float(variance.sum() + floor * dimensions)


def compute_fid(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
) -> float:
    """Compute the Fréchet distance between two Gaussians."""
    diff = mu1 - mu2
    diff_squared = np.sum(diff**2)
    covmean = matrix_square_root(matrix_square_root(sigma1) @ sigma2 @ matrix_square_root(sigma1))
    return float(diff_squared + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def compute_dispersion(features: np.ndarray, predicted_classes: np.ndarray, normalise: bool = True) -> float:
    """Dispersion score of Xie et al. (NeurIPS 2023): how far apart the predicted classes lie.

    It needs no training data. ``normalise`` scales every feature vector to unit
    length, which made the score more accurate in this study. If only one class is
    predicted there is nothing to separate, and the score takes a very low value.
    """
    features = np.asarray(features, dtype=np.float64)
    if normalise:
        features = features / np.linalg.norm(features, axis=1, keepdims=True)
    centre = features.mean(0)
    groups = [features[predicted_classes == label] for label in np.unique(predicted_classes)]
    between = sum(len(group) * np.sum((group.mean(0) - centre) ** 2) for group in groups)
    return float(np.log(max(between, 1e-6) / max(len(groups) - 1, 1)))
