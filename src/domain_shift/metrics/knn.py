"""Nearest-neighbour distances used by regression experiments."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def compute_average_knn_distance(source_features: np.ndarray, target_features: np.ndarray, k: int = 1, exclude_self: bool = False) -> float:
    """Compute the mean distance from source samples to target neighbours."""
    n_neighbors = k + 1 if exclude_self else k
    neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(target_features)
    distances, _ = neighbors.kneighbors(source_features)
    if exclude_self:
        distances = distances[:, 1:]
    return float(distances.mean())


def compute_beta_summation_difference(points: np.ndarray, point_added: np.ndarray, s: float, dist_matrix: np.ndarray | None = None, epsilon: float = 1e-6) -> float:
    """Compute the original pointwise beta-summation difference using NumPy."""
    points = np.asarray(points)
    point_added = np.atleast_2d(point_added)
    if dist_matrix is None:
        dist_matrix = _distance_matrix(points, points)
    before = np.exp(-s * dist_matrix) + epsilon * np.eye(len(points))
    try:
        sum_before = np.sum(np.linalg.solve(before, np.ones(len(points))))
    except np.linalg.LinAlgError:
        return np.nan
    distances = np.linalg.norm(points - point_added[0], axis=1)
    updated = np.zeros((len(points) + 1, len(points) + 1))
    updated[:-1, :-1] = dist_matrix
    updated[:-1, -1] = distances
    updated[-1, :-1] = distances
    after = np.exp(-s * updated) + epsilon * np.eye(len(updated))
    try:
        sum_after = np.sum(np.linalg.solve(after, np.ones(len(updated))))
    except np.linalg.LinAlgError:
        return np.nan
    return float(sum_after - sum_before)


def _distance_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    squared = np.sum(x**2, axis=1, keepdims=True) + np.sum(y**2, axis=1) - 2 * x @ y.T
    return np.sqrt(np.maximum(squared, 0.0))

