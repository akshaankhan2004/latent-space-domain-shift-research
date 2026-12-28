import numpy as np

from domain_shift.metrics import (
    compute_knn_indices,
    compute_pca_dimension,
    l2_normalize_data,
    neighborhood_overlap_with_ground_truth,
)


def test_l2_normalize_data_preserves_labels_and_normalizes_rows():
    features = np.array([[3.0, 4.0], [0.0, 0.0]])
    labels = np.array([0, 1])
    normalized, returned_labels = l2_normalize_data({"source": (features, labels)})["source"]
    np.testing.assert_allclose(normalized[0], [0.6, 0.8])
    np.testing.assert_allclose(normalized[1], [0.0, 0.0])
    np.testing.assert_array_equal(returned_labels, labels)


def test_knn_and_label_overlap_on_separated_points():
    features = np.array([[0.0], [0.1], [10.0], [10.1]])
    labels = np.array([0, 0, 1, 1])
    indices = compute_knn_indices(features, k=1)
    assert indices.shape == (4, 1)
    assert neighborhood_overlap_with_ground_truth(features, labels, k=1) == 1.0


def test_pca_dimension_is_deterministic_for_rank_one_data():
    features = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    dimension, explained = compute_pca_dimension(features, variance_threshold=0.9)
    assert dimension == 1
    assert explained.shape == (2,)

