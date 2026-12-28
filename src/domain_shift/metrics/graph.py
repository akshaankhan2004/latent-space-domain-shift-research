"""Graph-geometric metrics from the classification notebook."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def create_knn_graph(features: np.ndarray, n_neighbors: int = 10) -> np.ndarray:
    """Build the symmetric distance-weighted k-NN graph used by the source."""
    distances, indices = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(features).kneighbors(features)
    graph = np.full((len(features), len(features)), np.inf)
    np.fill_diagonal(graph, 0.0)
    for row, (row_distances, row_indices) in enumerate(zip(distances[:, 1:], indices[:, 1:])):
        graph[row, row_indices] = row_distances
    return np.minimum(graph, graph.T)


def compute_geodesic_metrics(graph) -> dict[str, float]:
    """Return mean and maximum finite shortest-path distances."""
    distances = graph.copy()
    for middle in range(len(distances)):
        distances = np.minimum(distances, distances[:, middle, None] + distances[None, middle, :])
    valid = np.isfinite(distances)
    return {"mean_geodesic_distance": float(np.mean(distances[valid])), "max_geodesic_distance": float(np.max(distances[valid]))}


def compute_spectral_metrics(graph, n_eigen: int = 10) -> dict[str, np.ndarray | float | None]:
    """Return normalized-Laplacian eigenvalues and the spectral gap."""
    degree = np.sum(np.where(np.isfinite(graph), graph, 0.0), axis=1)
    adjacency = np.where(np.isfinite(graph), graph, 0.0)
    laplacian_matrix = np.diag(degree) - adjacency
    scale = np.sqrt(np.maximum(degree, 1e-12))
    normalized = laplacian_matrix / scale[:, None] / scale[None, :]
    eigenvalues = np.linalg.eigvalsh(normalized)
    eigenvalues = np.sort(eigenvalues)[:n_eigen]
    return {"eigenvalues": eigenvalues, "spectral_gap": float(eigenvalues[1]) if len(eigenvalues) > 1 else None}
