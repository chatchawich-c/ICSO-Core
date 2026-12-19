"""Chirp-RUL: High-Breakdown Power-Law Chirp RUL Estimator (matches AnemoCore chirp_rul.rs)."""

from __future__ import annotations

import numpy as np


class ChirpRulModel:
    """Theil-Sen power-law chirp frequency-to-singularity RUL estimator."""

    def __init__(self, beta: float = 0.5) -> None:
        self.beta = float(beta)
        self.t_fail_: float = float("inf")

    def fit(self, times: np.ndarray, freqs: np.ndarray) -> "ChirpRulModel":
        t = np.asarray(times, dtype=np.float64)
        f = np.maximum(np.asarray(freqs, dtype=np.float64), 1e-12)
        y = np.power(f, -1.0 / self.beta)
        slopes: list[float] = []
        n = len(t)
        for i in range(n):
            for j in range(i + 1, n):
                dt = t[j] - t[i]
                if abs(dt) > 1e-12:
                    slopes.append((y[j] - y[i]) / dt)
        slope = float(np.median(slopes)) if slopes else -1e-6
        intercept = float(np.median(y - slope * t))
        self.t_fail_ = float(-intercept / slope) if abs(slope) > 1e-12 else float("inf")
        return self

    def predict_rul(self, t_now: float) -> float:
        return max(0.0, float(self.t_fail_ - float(t_now)))
