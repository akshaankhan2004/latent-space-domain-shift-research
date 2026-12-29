"""NumPy implementation of the Magnitude Dimension experiments."""

from __future__ import annotations

import numpy as np


def pairwise_euclidean(points: np.ndarray) -> np.ndarray:
    """Return a dense pairwise Euclidean distance matrix."""
    points = np.asarray(points)
    squared = np.sum(points**2, axis=1, keepdims=True)
    return np.sqrt(np.maximum(squared + squared.T - 2 * points @ points.T, 0.0))


def compute_magnitude(points: np.ndarray, s: float, regularization: float = 1e-6):
    """Compute the kernel magnitude by solving the original linear system."""
    points = np.asarray(points)
    if len(points) > 1000:
        points = points[np.random.choice(len(points), 1000, replace=False)]
    weights = np.exp(-s * pairwise_euclidean(points))
    weights += np.eye(len(points)) * regularization
    try:
        return float(np.sum(np.linalg.solve(weights, np.ones(len(points)))))
    except np.linalg.LinAlgError:
        return None


def compute_magnitude_dimension(points: np.ndarray, s_values: np.ndarray | None = None):
    """Estimate Magnitude Dimension from the steepest finite log-log slope."""
    points = np.asarray(points)
    if s_values is None:
        s_values = np.logspace(-20 / np.log(10), 20 / np.log(10), num=50, base=10.0)
    valid_s, magnitudes = [], []
    for s in s_values:
        magnitude = compute_magnitude(points, float(s))
        if magnitude is not None and magnitude > 0:
            valid_s.append(np.log(float(s)))
            magnitudes.append(np.log(magnitude))
    if len(valid_s) < 4:
        return None, None, None, None
    slopes = np.gradient(np.asarray(magnitudes), np.asarray(valid_s))
    return float(np.max(slopes)), valid_s, magnitudes, None

