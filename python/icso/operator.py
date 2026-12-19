"""High-level zero-copy NumPy/Polars wrappers for ICSO (no pandas)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from ._core import (
    chatterjee_xi,
    icso_step_5stage,
    py_antipodal_coincidence_check,
    py_certified_log_e_process,
    py_fast_theil_sen,
    py_fk_network_margin,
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


def _as_f32_1d(arr: Any) -> np.ndarray:
    """Convert NumPy array or Polars Series to contiguous float32 without pandas."""
    if hasattr(arr, "to_numpy"):
        try:
            arr = arr.to_numpy(zero_copy_only=True)
        except Exception:
            arr = arr.to_numpy()
    out = np.asarray(arr, dtype=np.float32)
    return np.ascontiguousarray(out.ravel())


def _as_f64_1d(arr: Any) -> np.ndarray:
    """Convert NumPy array or Polars Series to contiguous float64 without pandas."""
    if hasattr(arr, "to_numpy"):
        try:
            arr = arr.to_numpy(zero_copy_only=True)
        except Exception:
            arr = arr.to_numpy()
    out = np.asarray(arr, dtype=np.float64)
    return np.ascontiguousarray(out.ravel())


@dataclass
class RankEProcessGuard:
    """Anytime-valid sequential Rank e-Process monitor."""

    alpha: float = 0.05
    lambda_bet: float = 0.75
    wealth: float = 1.0
    steps: int = 0

    def update(self, rank_u: float) -> bool:
        if not (0.0 <= rank_u <= 1.0):
            raise ValueError("rank_u must be in [0, 1]")
        factor = max(1e-6, 1.0 + self.lambda_bet * (rank_u - 0.5))
        self.wealth *= factor
        self.steps += 1
        return self.wealth >= (1.0 / self.alpha)

    def evaluate_sequence(self, ranks_u: Any) -> tuple[float, bool]:
        arr = _as_f32_1d(ranks_u)
        return py_rank_e_process(arr, self.lambda_bet, self.alpha)


class ICSOOperator:
    """High-level 5-Stage Invariant Causal Sheaf-Operator."""

    def __init__(
        self,
        alpha: float = 0.05,
        schrodinger_h: float = 0.25,
        conservation_target: float = 1.0,
    ) -> None:
        self.alpha = alpha
        self.schrodinger_h = schrodinger_h
        self.conservation_target = conservation_target

    def step(
        self,
        signal: Any,
        edge_u: np.ndarray,
        edge_v: np.ndarray,
        edge_w: Any,
        d_diag: Any,
        rank_u: float = 0.5,
    ) -> dict[str, Any]:
        sig = _as_f32_1d(signal)
        ew = _as_f32_1d(edge_w)
        dd = _as_f32_1d(d_diag)
        eu = np.ascontiguousarray(np.asarray(edge_u, dtype=np.uintp))
        ev = np.ascontiguousarray(np.asarray(edge_v, dtype=np.uintp))
        state, bound_states, energy, l1_tv, wealth, alarm, csum = icso_step_5stage(
            sig, eu, ev, ew, dd, rank_u, self.alpha, self.schrodinger_h, self.conservation_target
        )
        return {
            "state": state,
            "bound_states": bound_states,
            "energy_invariant": energy,
            "l1_total_variation": l1_tv,
            "e_wealth": wealth,
            "alarm_triggered": alarm,
            "conserved_sum": csum,
        }

    @staticmethod
    def chatterjee(x: Any, y: Any) -> tuple[float, float]:
        return chatterjee_xi(_as_f32_1d(x), _as_f32_1d(y))

    @staticmethod
    def theil_sen(x: Any, y: Any) -> tuple[float, float]:
        return py_fast_theil_sen(_as_f32_1d(x), _as_f32_1d(y))

    @staticmethod
    def spatial_median(points: np.ndarray) -> tuple[np.ndarray, int]:
        pts = np.ascontiguousarray(np.asarray(points, dtype=np.float32))
        return py_spatial_median(pts)

    @staticmethod
    def woodbury_solve(d_diag: Any, u_mat: np.ndarray, rhs: Any) -> np.ndarray:
        return py_woodbury_sem_solve(
            _as_f32_1d(d_diag),
            np.ascontiguousarray(np.asarray(u_mat, dtype=np.float32)),
            _as_f32_1d(rhs),
        )

    @staticmethod
    def project_conservation(x: Any, target_sum: float = 1.0) -> tuple[np.ndarray, float]:
        return py_project_conservation(_as_f32_1d(x), target_sum)

    @staticmethod
    def lyapunov_margin(a_mat: np.ndarray, q_mat: np.ndarray | None = None) -> float:
        a = np.ascontiguousarray(np.asarray(a_mat, dtype=np.float64))
        q = np.eye(a.shape[0], dtype=np.float64) if q_mat is None else np.ascontiguousarray(np.asarray(q_mat, dtype=np.float64))
        return py_lyapunov_margin(a, q)

    @staticmethod
    def certified_log_e_process(
        ranks_u: Any, lambda_bet: float = 0.75, alpha: float = 0.05
    ) -> tuple[float, float, bool]:
        return py_certified_log_e_process(_as_f64_1d(ranks_u), lambda_bet, alpha)

    @staticmethod
    def tightened_safe_projection(
        x: Any, target_sum: float = 1.0, lower: float = 0.0, upper: float = 1.0, eps_fp: float = 1e-5
    ) -> np.ndarray:
        return py_tightened_safe_projection(_as_f32_1d(x), target_sum, lower, upper, eps_fp)

    @staticmethod
    def ph_avf_step(
        z_k: Any, j_mat: np.ndarray, r_diag: float = 0.0, dt: float = 0.01
    ) -> tuple[np.ndarray, float, float]:
        return py_ph_avf_step(
            _as_f32_1d(z_k), np.ascontiguousarray(np.asarray(j_mat, dtype=np.float32)), r_diag, dt
        )

    @staticmethod
    def antipodal_coincidence_check(left: Any, right: Any) -> float:
        return py_antipodal_coincidence_check(_as_f32_1d(left), _as_f32_1d(right))

    @staticmethod
    def pontryagin_shadow_derate(
        p_nom: float, lambda_shadow: float, thermal_sens: float, p_min: float = 0.0, p_max: float = 1.0
    ) -> float:
        return py_pontryagin_shadow_derate(p_nom, lambda_shadow, thermal_sens, p_min, p_max)

    @staticmethod
    def thermal_zoh_cbf_project(
        u_nom: Any,
        temp_curr_k: float,
        temp_max_k: float,
        temp_amb_nom_k: float,
        delta_amb_k: float,
        a_decay: float,
        b_gain: float,
        u_min: float = 0.0,
        u_max: float = 1.0,
        eps_fp: float = 1e-7,
    ) -> np.ndarray:
        return py_thermal_zoh_cbf_project(
            _as_f64_1d(u_nom),
            temp_curr_k,
            temp_max_k,
            temp_amb_nom_k,
            delta_amb_k,
            a_decay,
            b_gain,
            u_min,
            u_max,
            eps_fp,
        )

    @staticmethod
    def fk_network_margin(delta_fk: float, lambda1_k: float = 0.0) -> float:
        return py_fk_network_margin(delta_fk, lambda1_k)

    @staticmethod
    def pi_cons_fk_clamp(theta: Any, theta_safe: float = 0.85) -> tuple[np.ndarray, int]:
        return py_pi_cons_fk_clamp(_as_f64_1d(theta), theta_safe)
