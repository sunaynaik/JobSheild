"""Serializable ensemble and feature-view wrappers for scikit-learn pipelines."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class MaskedClassifier(BaseEstimator, ClassifierMixin):
    """Wrap a classifier so it trains/predicts on a selected column index array."""

    def __init__(self, estimator: object, indices: np.ndarray):
        self.estimator = estimator
        self.indices = np.asarray(indices, dtype=np.int32)
        self.classes_ = np.array([0, 1], dtype=int)

    def fit(self, X, y):
        self.estimator.fit(X[:, self.indices], y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X[:, self.indices])

    def predict(self, X) -> np.ndarray:
        return self.estimator.predict(X[:, self.indices])


class WeightedBlendClassifier(BaseEstimator, ClassifierMixin):
    """Blend predicted probabilities from already-fitted base classifiers."""

    def __init__(self, estimators: Sequence[tuple[str, object]], weights: Sequence[float]):
        self.estimators = list(estimators)
        total = float(sum(weights))
        if total <= 0:
            raise ValueError("Ensemble weights must sum to a positive value.")
        self.weights = [float(w) / total for w in weights]
        self.classes_ = np.array([0, 1], dtype=int)

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X) -> np.ndarray:
        prob_pos = np.zeros(X.shape[0], dtype=np.float64)
        for (_, clf), w in zip(self.estimators, self.weights):
            if w <= 0:
                continue
            prob_pos += w * clf.predict_proba(X)[:, 1]
        prob_pos = np.clip(prob_pos, 0.0, 1.0)
        return np.column_stack([1.0 - prob_pos, prob_pos])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
