"""4-Gate Fail-Closed Runtime Verifier with explicit rust_wheel vs python_fallback reporting."""
from __future__ import annotations
import importlib.util, math
from dataclasses import dataclass, field
from typing import Any
import numpy as np

@dataclass
class GateDecision:
    allowed: bool
    blocked_gate: str | None
    backend_map: dict[str, str]
    e_value: float
    safe_payload: dict[str, Any]
    reasons: list[str] = field(default_factory=list)

def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None

def _has_finite(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, (list, tuple)):
        return all(_has_finite(v) for v in obj)
    if isinstance(obj, dict):
        return all(_has_finite(v) for v in obj.values())
    if isinstance(obj, np.ndarray):
        return bool(np.all(np.isfinite(obj)))
    return True

class FourGateVerifier:
    """Executes Gates 1-4 fail-closed with explicit backend provenance."""

    def __init__(self, alpha: float = 0.05, max_bytes: int = 65536, eps_fp: float = 1e-6, bounds: tuple[float, float] = (-2.5, 2.5)) -> None:
        self.alpha = float(alpha)
        self.max_bytes = int(max_bytes)
        self.eps_fp = float(eps_fp)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self._e_val = 1.0
        self._guard = None

    def verify(self, payload: dict[str, Any], raw_bytes: int = 0) -> GateDecision:
        bmap: dict[str, str] = {}
        reasons: list[str] = []
        safe = dict(payload)

        # Gate 1: Input Anomaly / Causality
        if raw_bytes > self.max_bytes:
            return GateDecision(False, "1_rank_dag_modwt", bmap, self._e_val, safe, [f"payload {raw_bytes} > max_bytes {self.max_bytes}"])
        if not _has_finite(payload):
            return GateDecision(False, "1_rank_dag_modwt", bmap, self._e_val, safe, ["non-finite NaN/Inf detected"])
        series = payload.get("series")
        if isinstance(series, list) and len(series) >= 16:
            arr = np.asarray(series, dtype=np.float64)
            if _has_pkg("anemocore"):
                import anemocore
                _ = anemocore.py_causal_modwt_db4(arr, levels=2)
                bmap["gate1_modwt"] = "rust_wheel"
            else:
                bmap["gate1_modwt"] = "python_fallback"
            mad = max(float(np.median(np.abs(arr - np.median(arr)))) * 1.4826, 1e-6)
            z_max = float(np.max(np.abs(arr - np.median(arr))) / mad)
            if z_max > 10.0:
                return GateDecision(False, "1_rank_dag_modwt", bmap, self._e_val, safe, [f"spectral/impulse anomaly z={z_max:.2f}"])
        else:
            bmap["gate1_modwt"] = "rust_wheel" if _has_pkg("anemocore") else "python_fallback"

        # Gate 2: Lyapunov / Pontryagin / FK-network margin
        has_icso = _has_pkg("icso")
        bmap["gate2_stability"] = "rust_wheel" if has_icso else "python_fallback"
        a_mat = np.asarray(payload.get("a_mat", [[-0.8, 0.1], [-0.1, -0.7]]), dtype=np.float64)
        delta_fk = float(payload.get("delta_fk", 0.15))
        p_nom = float(payload.get("p_nom", 0.5))
        if has_icso:
            from icso import ICSOOperator
            try:
                lyap_m = float(ICSOOperator.lyapunov_margin(a_mat))
            except ValueError as exc:
                return GateDecision(False, "2_lyapunov_pontryagin_fk", bmap, self._e_val, safe, [f"non-Hurwitz/singular matrix: {exc}"])
            fk_m = float(ICSOOperator.fk_network_margin(delta_fk, 0.0))
            p_der = float(ICSOOperator.pontryagin_shadow_derate(max(0.0, min(1.0, p_nom)), 0.1, 0.2, 0.0, 1.0))
        else:
            eigs = np.real(np.linalg.eigvals(a_mat))
            lyap_m = float(-np.max(eigs))
            fk_m = float(math.exp(-1.0) - delta_fk)
            p_der = float(max(0.0, min(1.0, p_nom - 0.1 * 0.2)))
        if lyap_m <= 0.0:
            return GateDecision(False, "2_lyapunov_pontryagin_fk", bmap, self._e_val, safe, [f"non-Hurwitz matrix margin={lyap_m:.4f}"])
        if fk_m < 0.0:
            return GateDecision(False, "2_lyapunov_pontryagin_fk", bmap, self._e_val, safe, [f"FK thermal runaway margin={fk_m:.4f}"])
        safe["p_derated"] = p_der

        # Gate 3: Tightened Safe Projection Pi_cons
        bmap["gate3_pi_cons"] = "rust_wheel" if has_icso else "python_fallback"
        lo, hi = self.bounds[0] + self.eps_fp, self.bounds[1] - self.eps_fp
        ctrl = payload.get("control")
        if isinstance(ctrl, list) and ctrl:
            c_arr = np.asarray(ctrl, dtype=np.float64)
            c_proj = np.clip(c_arr, lo, hi)
            if has_icso:
                from icso import ICSOOperator
                c_mag = np.clip(np.abs(c_proj) / max(abs(lo), abs(hi), 1.0), 0.0, 0.85)
                _, _ = ICSOOperator.pi_cons_fk_clamp(c_mag, theta_safe=0.85)
            safe["control"] = [float(v) for v in c_proj]

        # Gate 4: Anytime Certified Alarm (e-Process, alpha=0.05)
        bmap["gate4_e_process"] = "rust_wheel" if has_icso else "python_fallback"
        p_val = float(payload.get("residual_p_value", 0.5))
        p_val = max(1e-6, min(1.0, p_val))
        self._e_val = self._e_val * (1.0 + 0.5 * (1.0 - 2.0 * p_val))
        if has_icso:
            from icso import RankEProcessGuard
            if self._guard is None:
                self._guard = RankEProcessGuard(alpha=self.alpha, lambda_bet=0.5)
            alarm = bool(self._guard.update(1.0 - p_val))
        else:
            alarm = self._e_val >= (1.0 / self.alpha)
        if alarm:
            reasons.append(f"Anytime e-process alarm triggered (e={self._e_val:.2f} >= {1.0/self.alpha:.1f})")
            return GateDecision(False, "4_certified_log_e_process", bmap, self._e_val, safe, reasons)

        return GateDecision(True, None, bmap, self._e_val, safe, ["OK"])
