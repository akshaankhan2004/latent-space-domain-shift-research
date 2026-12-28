import numpy as np

from domain_shift.metrics import (
    compute_distribution_stats,
    compute_fid,
    compute_mmd,
    compute_wasserstein_distance,
)


def test_distribution_stats_matches_sample_statistics():
    features = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    mean, covariance = compute_distribution_stats(features)
    np.testing.assert_allclose(mean, [2.0, 3.0])
    np.testing.assert_allclose(covariance, np.cov(features, rowvar=False))


def test_identical_distributions_have_zero_shift_metrics():
    features = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    mean, covariance = compute_distribution_stats(features)
    assert abs(compute_fid(mean, covariance, mean, covariance)) < 1e-8
    assert abs(compute_wasserstein_distance(mean, covariance, mean, covariance)) < 1e-8
    assert abs(compute_mmd(features, features)) < 1e-8

