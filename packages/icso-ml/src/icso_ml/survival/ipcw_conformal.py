"""Circular-Tobit / 89: Inverse-Propensity-Weighted Split-Conformal Calibrator."""

from __future__ import annotations

import numpy as np


class IPCWConformalCalibrator:
    """Weighted quantile split-conformal intervals under MNAR observation propensity."""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.q_hat_: float = 0.0

    def fit(self, residuals: np.ndarray, propensities: np.ndarray) -> "IPCWConformalCalibrator":
        res = np.abs(np.asarray(residuals, dtype=np.float64))
        prop = np.clip(np.asarray(propensities, dtype=np.float64), 1e-3, 1.0)
        weights = 1.0 / prop
        order = np.argsort(res, kind="mergesort")
        sorted_r = res[order]
        sorted_w = weights[order]
        total_w = float(np.sum(sorted_w)) + float(np.max(sorted_w))
        cdf = np.cumsum(sorted_w) / total_w
        target = 1.0 - self.alpha
        idx = int(np.searchsorted(cdf, target, side="left"))
        idx = min(idx, len(sorted_r) - 1)
        self.q_hat_ = float(sorted_r[idx])
        return self

    def predict_interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yp = np.asarray(y_pred, dtype=np.float64)
        return yp - self.q_hat_, yp + self.q_hat_
