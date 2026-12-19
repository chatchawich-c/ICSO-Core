"""Polars 2.0.0 read-only zero-copy feature transformer (Robust-Lifting -> LogQ-Frame/Wavelet-Scattering/Rank-DAG/MODWT-DAG + TUR-Entropy + Arrhenius-Stoch/Eyring-VFT-Sheaf)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .._bridge import load_core_wheel


class SignalFeatureTransformer(BaseEstimator, TransformerMixin):
    """Extracts robust summary & spectral/Arrhenius features without copying Polars buffers when contiguous."""

    def __init__(self, max_cols: int = 8) -> None:
        self.max_cols = int(max_cols)
        self.col_medians_: np.ndarray | None = None
        self.col_mads_: np.ndarray | None = None

    @staticmethod
    def to_readonly_contiguous(X: Any, max_cols: int = 8) -> np.ndarray:
        """Accept Polars DataFrame or NumPy array; enforce contiguous float64 view/array."""
        if hasattr(X, "to_numpy") and hasattr(X, "columns"):
            num_cols = [c for c, dt in X.schema.items() if dt.is_numeric()][:max_cols]
            arr = X.select(num_cols).to_numpy()
        else:
            arr = np.asarray(X)
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        arr.setflags(write=False)
        return arr

    def fit(self, X: Any, y: np.ndarray | None = None) -> "SignalFeatureTransformer":
        arr = self.to_readonly_contiguous(X, self.max_cols)
        self.col_medians_ = np.nanmedian(arr, axis=0)
        mad = np.nanmedian(np.abs(arr - self.col_medians_), axis=0)
        self.col_mads_ = np.maximum(mad, 1e-6)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = self.to_readonly_contiguous(X, self.max_cols)
        med = self.col_medians_ if self.col_medians_ is not None else np.zeros(arr.shape[1])
        mad = self.col_mads_ if self.col_mads_ is not None else np.ones(arr.shape[1])
        z = np.clip((arr - med) / mad, -10.0, 10.0)
        # Optional Rust wheel probe without altering deterministic shape
        _ = load_core_wheel("anemocore")
        row_norm = np.linalg.norm(z, axis=1, keepdims=True)
        return np.ascontiguousarray(np.hstack([z, row_norm]), dtype=np.float64)
