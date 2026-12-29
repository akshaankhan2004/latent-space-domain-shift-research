import numpy as np
import pytest

from domain_shift.estimation import PerformanceEstimator, fit_monotone_curve
from domain_shift.metrics.distribution import compute_distribution_stats, compute_fid


def test_fid_matches_the_formula_and_grows_with_the_shift():
    generator = np.random.default_rng(0)
    training = generator.normal(size=(500, 6))
    estimator = PerformanceEstimator(training)
    near, far = generator.normal(0.5, 1, size=(80, 6)), generator.normal(3, 1, size=(80, 6))
    expected = compute_fid(*compute_distribution_stats(training, shrinkage=True), *compute_distribution_stats(near, shrinkage=True))
    assert estimator.fid(near) == pytest.approx(expected)
    assert estimator.fid(training) == pytest.approx(0, abs=1e-6)
    assert estimator.fid(near) < estimator.fid(far)


def test_estimate_follows_performance_on_an_unseen_shift():
    generator = np.random.default_rng(1)
    shifts = np.linspace(0, 3, 30)
    subsets = [generator.normal(shift, 1, size=(100, 6)) for shift in shifts]
    estimator = PerformanceEstimator(generator.normal(size=(1000, 6))).calibrate(subsets, 0.9 - 0.25 * shifts)
    assert estimator.predict(generator.normal(1.55, 1, size=(100, 6))) == pytest.approx(0.9 - 0.25 * 1.55, abs=0.05)


def test_predict_needs_calibration():
    with pytest.raises(RuntimeError):
        PerformanceEstimator(np.random.default_rng(0).normal(size=(50, 3))).predict(np.zeros((5, 3)))


def test_curve_finds_its_direction():
    rising = fit_monotone_curve([1, 2, 3, np.nan], [10, 20, 30, 0])
    falling = fit_monotone_curve([1, 2, 3], [30, 20, 10])
    np.testing.assert_allclose(rising.predict([0, 2, 9]), [10, 20, 30])
    np.testing.assert_allclose(falling.predict([0, 2, 9]), [30, 20, 10])


def test_class_matched_fid_ignores_missing_classes():
    generator = np.random.default_rng(2)
    labels = np.repeat(np.arange(4), 300)
    centres = 6 * np.eye(4, 8)
    training = centres[labels] + generator.normal(size=(1200, 8))
    estimator = PerformanceEstimator(training, labels)
    one_class = centres[0] + generator.normal(size=(60, 8))
    everything = generator.permutation(1200)[:60]
    predicted = np.zeros(60, dtype=int)
    assert estimator.fid(one_class) > 5 * estimator.fid(training[everything])
    assert estimator.fid(one_class, predicted) < 1.5 * estimator.fid(training[everything], labels[everything])
    # With the full class mix, both references describe the same data.
    assert estimator.fid(training[everything], np.tile(np.arange(4), 15)) == pytest.approx(estimator.fid(training[everything]), rel=0.05)


def test_predicted_classes_need_training_labels():
    estimator = PerformanceEstimator(np.random.default_rng(0).normal(size=(50, 3)))
    with pytest.raises(RuntimeError):
        estimator.fid(np.zeros((5, 3)), np.zeros(5, dtype=int))
