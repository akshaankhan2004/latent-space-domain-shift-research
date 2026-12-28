"""PH0-style metrics implemented with NumPy only.

For a Vietoris--Rips filtration, finite H0 death times equal the edge lengths
of a minimum spanning tree. The implementation therefore computes PH0
lifetime sums through a dense Prim MST, which is sufficient for the small
subsamples used in the original exploratory notebook.
"""

from __future__ import annotations

import numpy as np

from .magnitude_dimension import pairwise_euclidean


def ph0_lifetimes(points: np.ndarray) -> np.ndarray:
    """Return finite PH0 lifetimes represented by the MST edge lengths."""
    distances = pairwise_euclidean(np.asarray(points))
    n = len(distances)
    if n < 2:
        return np.array([], dtype=float)
    visited = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    best[0] = 0.0
    edges = []
    for _ in range(n):
        index = int(np.argmin(np.where(visited, np.inf, best)))
        visited[index] = True
        if best[index] > 0:
            edges.append(best[index])
        best = np.minimum(best, distances[index])
    return np.asarray(edges, dtype=float)


def compute_lifetime_sum(points: np.ndarray, alpha: float = 1.0) -> float:
    """Sum finite PH0 lifetimes raised to ``alpha``."""
    return float(np.sum(ph0_lifetimes(points) ** alpha))


def compute_ph_dimension(points: np.ndarray, n_min: int = 10, delta: int = 2, alpha: float = 1.0, seed: int | None = None) -> float:
    """Estimate PH dimension from log sample size versus PH0 energy."""
    points = np.asarray(points)
    rng = np.random.default_rng(seed)
    n_values, energies = [], []
    for n in range(n_min, len(points) + 1, delta):
        sample = points[rng.choice(len(points), n, replace=False)]
        energy = compute_lifetime_sum(sample, alpha)
        if energy > 0:
            n_values.append(np.log(n))
            energies.append(np.log(energy))
    if len(n_values) < 2:
        raise ValueError("Not enough valid samples to estimate PH dimension")
    slope, _ = np.polyfit(n_values, energies, 1)
    return float(alpha / (1 - slope))

