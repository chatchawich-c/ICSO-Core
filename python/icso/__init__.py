"""ICSO (Invariant Causal Sheaf-Operator) Python API (Zero-Copy NumPy float32 / Polars)."""

from __future__ import annotations

from ._core import (
    chatterjee_xi,
    icso_step_5stage,
    py_anderson_darling_pw,
    py_fast_theil_sen,
    py_fp_spectral_gap,
    py_project_conservation,
    py_rank_e_process,
    py_spatial_median,
    py_woodbury_sem_solve,
)
from .operator import ICSOOperator, RankEProcessGuard

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ICSOOperator",
    "RankEProcessGuard",
    "icso_step_5stage",
    "chatterjee_xi",
    "py_fast_theil_sen",
    "py_spatial_median",
    "py_rank_e_process",
    "py_anderson_darling_pw",
    "py_woodbury_sem_solve",
    "py_project_conservation",
    "py_fp_spectral_gap",
]
