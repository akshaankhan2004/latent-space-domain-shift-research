"""Metric implementations extracted from the original research notebooks."""

from .distribution import (
    compute_distribution_stats,
    compute_fid,
    compute_mmd,
    compute_wasserstein_distance,
)
from .geometry import (
    compute_knn_indices,
    compute_pca_dimension,
    compute_twonn,
    compute_twonn_intrinsic_dimension,
    l2_normalize_data,
    neighborhood_overlap_with_ground_truth,
)
from .graph import compute_geodesic_metrics, compute_spectral_metrics, create_knn_graph
from .magnitude_dimension import compute_magnitude, compute_magnitude_dimension
from .topology import compute_lifetime_sum, compute_ph_dimension, ph0_lifetimes

__all__ = [
    "compute_distribution_stats",
    "compute_fid",
    "compute_knn_indices",
    "compute_mmd",
    "compute_pca_dimension",
    "compute_twonn",
    "compute_twonn_intrinsic_dimension",
    "compute_wasserstein_distance",
    "l2_normalize_data",
    "neighborhood_overlap_with_ground_truth",
    "compute_geodesic_metrics",
    "compute_spectral_metrics",
    "create_knn_graph",
    "compute_magnitude",
    "compute_magnitude_dimension",
    "compute_lifetime_sum",
    "compute_ph_dimension",
    "ph0_lifetimes",
]
