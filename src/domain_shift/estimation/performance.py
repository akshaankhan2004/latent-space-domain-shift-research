"""Estimate a model's performance on unlabelled data from its latent space."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

from domain_shift.metrics.distribution import compute_distribution_stats, compute_shrunk_root, matrix_square_root


class PerformanceEstimator:
    """Turn the FID between new data and the training data into an accuracy or error estimate.

    1. ``PerformanceEstimator(training_features)`` stores where the training data sits.
    2. ``calibrate(subsets, performance)`` learns how performance changes with FID,
       using small labelled subsets that were corrupted artificially.
    3. ``predict(new_features)`` needs only a few unlabelled images from the new domain.

    FID depends on the number of images, so calibrate with subsets of the same
    size as the ones you will predict on.

    When the new images may cover only some classes, also pass ``training_labels``
    here and the model's predicted classes to the other methods. The training data
    is then re-weighted to the class mix that the model predicts (class-matched FID).
    """

    def __init__(self, training_features: np.ndarray, training_labels: np.ndarray | None = None) -> None:
        features = np.asarray(training_features, dtype=np.float64)
        self.mean, self.covariance = compute_distribution_stats(features, shrinkage=True)
        self._root = matrix_square_root(self.covariance)
        self._curve: IsotonicRegression | None = None
        self._classes: tuple[np.ndarray, np.ndarray] | None = None
        if training_labels is not None:
            groups = [features[np.asarray(training_labels) == label] for label in range(int(np.max(training_labels)) + 1)]
            self._classes = np.stack([group.mean(0) for group in groups]), np.stack([np.cov(group, rowvar=False, bias=True) for group in groups])

    def fid(self, features: np.ndarray, predicted_classes: np.ndarray | None = None) -> float:
        """Return the FID between a subset and the training data."""
        features = np.asarray(features, dtype=np.float64)
        if predicted_classes is None:
            mean, covariance = compute_distribution_stats(features, shrinkage=True)
            reference_mean, reference_trace = self.mean, np.trace(self.covariance)
            trace, overlap = np.trace(covariance), np.linalg.eigvalsh(self._root @ covariance @ self._root)
        else:
            reference_mean, reference_covariance = self._matched_reference(predicted_classes)
            mean, root, trace = compute_shrunk_root(features)
            reference_trace, overlap = np.trace(reference_covariance), np.linalg.eigvalsh(root @ reference_covariance @ root)
        return float(np.sum((reference_mean - mean) ** 2) + reference_trace + trace - 2 * np.sqrt(np.clip(overlap, 0, None)).sum())

    def _matched_reference(self, predicted_classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of training data mixed in the proportions of the predicted classes."""
        if self._classes is None:
            raise RuntimeError("Pass training_labels to PerformanceEstimator to use predicted classes")
        means, covariances = self._classes
        share = np.bincount(predicted_classes, minlength=len(means)) / len(predicted_classes)
        mean = share @ means
        offsets = means - mean
        return mean, np.tensordot(share, covariances, 1) + (offsets.T * share) @ offsets

    def calibrate(self, subsets: Sequence[np.ndarray], performance: Sequence[float], predicted_classes: Sequence[np.ndarray] | None = None) -> "PerformanceEstimator":
        """Fit the FID-to-performance curve on labelled, artificially corrupted subsets."""
        classes = [None] * len(subsets) if predicted_classes is None else predicted_classes
        self._curve = fit_monotone_curve([self.fid(*pair) for pair in zip(subsets, classes)], performance)
        return self

    def predict(self, features: np.ndarray, predicted_classes: np.ndarray | None = None) -> float:
        """Estimate performance on an unlabelled subset."""
        if self._curve is None:
            raise RuntimeError("Call calibrate() before predict()")
        return float(self._curve.predict([self.fid(features, predicted_classes)])[0])


def fit_monotone_curve(metric: Sequence[float], performance: Sequence[float]) -> IsotonicRegression:
    """Fit a curve that may only rise or only fall; the direction is learned from the data."""
    metric, performance = np.asarray(metric, dtype=float), np.asarray(performance, dtype=float)
    usable = np.isfinite(metric)
    metric, performance = metric[usable], performance[usable]
    rising = np.ptp(metric) == 0 or np.corrcoef(rankdata(metric), rankdata(performance))[0, 1] >= 0
    return IsotonicRegression(increasing=bool(rising), out_of_bounds="clip").fit(metric, performance)
