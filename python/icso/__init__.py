"""ICSO (Invariant Causal Sheaf-Operator) Python API (Zero-Copy NumPy float32 / Polars)."""

from __future__ import annotations

from ._core import (
    chatterjee_xi,
    icso_step_5stage,
    py_anderson_darling_pw,
    py_antipodal_coincidence_check,
    py_certified_log_e_process,
    py_fast_theil_sen,
    py_fk_network_margin,
    py_fp_spectral_gap,
    py_lyapunov_margin,
    py_ph_avf_step,
    py_pi_cons_fk_clamp,
    py_pontryagin_shadow_derate,
    py_project_conservation,
    py_rank_e_process,
    py_spatial_median,
    py_thermal_zoh_cbf_project,
    py_tightened_safe_projection,
    py_woodbury_sem_solve,
)
from .operator import ICSOOperator, RankEProcessGuard

__version__ = "0.1.4"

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
    "py_lyapunov_margin",
    "py_certified_log_e_process",
    "py_tightened_safe_projection",
    "py_ph_avf_step",
    "py_antipodal_coincidence_check",
    "py_pontryagin_shadow_derate",
    "py_thermal_zoh_cbf_project",
    "py_fk_network_margin",
    "py_pi_cons_fk_clamp",
]
