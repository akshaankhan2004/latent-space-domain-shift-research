import numpy as np

from domain_shift.metrics.distribution import compute_dispersion, compute_distribution_stats, compute_fid
from domain_shift.metrics.geometry import compute_pca_dimension, compute_twonn


def test_distribution_stats_match_sample_statistics():
    features = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    mean, covariance = compute_distribution_stats(features)
    np.testing.assert_allclose(mean, [2.0, 3.0])
    np.testing.assert_allclose(covariance, np.cov(features, rowvar=False))


def test_fid_is_zero_for_identical_data_and_known_for_shifted_gaussians():
    identity = np.eye(3)
    assert abs(compute_fid(np.zeros(3), identity, np.zeros(3), identity)) < 1e-8
    # Distance between means 3, covariances I and 4I: 9 + 3 * (1 - 2) ** 2
    assert abs(compute_fid(np.zeros(3), identity, np.array([3.0, 0, 0]), 4 * identity) - 12) < 1e-8


def test_dispersion_matches_the_formula_and_grows_with_the_distance_between_classes():
    features, predicted = np.array([[0.0, 1.0], [0.0, 3.0], [4.0, 1.0], [4.0, 3.0]]), np.array([0, 0, 7, 7])
    # Class centres (0, 2) and (4, 2), overall centre (2, 2): 2 * 4 + 2 * 4, divided by 2 classes - 1
    assert abs(compute_dispersion(features, predicted, normalise=False) - np.log(16)) < 1e-9
    assert compute_dispersion(2 * features, predicted, normalise=False) > np.log(16)
    assert abs(compute_dispersion(2 * features, predicted) - compute_dispersion(features, predicted)) < 1e-9


def test_dispersion_is_very_low_when_only_one_class_is_predicted():
    features = np.random.default_rng(0).normal(size=(20, 4))
    assert compute_dispersion(features, np.zeros(20, dtype=int)) < compute_dispersion(features, np.arange(20) % 2) - 5


def test_pca_dimension_of_a_line_is_one():
    features = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    dimension, explained = compute_pca_dimension(features, variance_threshold=0.9)
    assert dimension == 1
    assert explained.shape == (2,)


def test_twonn_recovers_the_dimension_of_a_plane():
    points = np.random.default_rng(0).random((800, 2)) @ np.random.default_rng(1).normal(size=(2, 10))
    assert 1.5 < compute_twonn(points) < 2.5
