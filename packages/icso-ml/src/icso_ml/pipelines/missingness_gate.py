"""Missingness-Gate: Missingness Gate (MCAR/MAR/MNAR propensities & audit skeleton)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MissingnessGate(BaseEstimator, TransformerMixin):
    """Computes missingness masks and bounded observational propensities (Missingness-Gate skeleton)."""

    def __init__(self, min_propensity: float = 0.25) -> None:
        self.min_propensity = float(min_propensity)
        self.miss_rates_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "MissingnessGate":
        arr = np.asarray(X, dtype=np.float64)
        self.miss_rates_ = np.mean(~np.isfinite(arr), axis=0)
        return self

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float64)
        mask = np.isfinite(arr)
        prop = np.clip(np.mean(mask, axis=1), self.min_propensity, 1.0)
        clean = np.where(mask, arr, 0.0)
        return clean, prop
