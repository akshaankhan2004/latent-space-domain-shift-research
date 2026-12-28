"""Simple calibration estimators used by classification and regression."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def fit_accuracy_estimator(metrics: np.ndarray, accuracy: np.ndarray, nonlinear: bool = False):
    """Fit a linear or degree-two calibration model for classification accuracy."""
    model = make_pipeline(PolynomialFeatures(2), LinearRegression()) if nonlinear else LinearRegression()
    model.fit(metrics, accuracy)
    return model


def fit_mse_estimator(metrics: np.ndarray, mse: np.ndarray, nonlinear: bool = False):
    """Fit a linear or degree-two calibration model for regression MSE."""
    model = make_pipeline(PolynomialFeatures(2), LinearRegression()) if nonlinear else LinearRegression()
    model.fit(metrics, mse)
    return model


def predict_from_metrics(model, metrics: np.ndarray) -> np.ndarray:
    """Predict performance from a fitted calibration model."""
    return np.asarray(model.predict(metrics))

