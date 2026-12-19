"""Circular-Tobit: Circular-Tobit Olsen (gamma, h) Objective for Bounded Wind Power (np.float64)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import erfcx, ndtr

_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def encode_circular_angles(theta_deg: np.ndarray, harmonics: tuple[int, ...] = (1, 2)) -> np.ndarray:
    """Map circular angles in degrees to continuous [cos(k*theta), sin(k*theta)] features."""
    rad = np.deg2rad(np.asarray(theta_deg, dtype=np.float64))
    cols: list[np.ndarray] = []
    for k in harmonics:
        cols.append(np.cos(k * rad))
        cols.append(np.sin(k * rad))
    return np.column_stack(cols).astype(np.float64, copy=False)


def _laplace_cf_mills_minus_t(t: np.ndarray, depth: int = 28) -> np.ndarray:
    """Evaluate lambda(-t) - t = 1 / (t + 2/(t + 3/(t + ...))) for t > 0."""
    t_arr = np.asarray(t, dtype=np.float64)
    cf = np.zeros_like(t_arr, dtype=np.float64)
    for k in range(depth, 1, -1):
        cf = float(k) / (t_arr + cf)
    return 1.0 / (t_arr + cf)


def inv_mills_ratio(z: np.ndarray | float) -> np.ndarray:
    """Compute phi(z) / Phi(z) stably in float64 using scipy.special.erfcx."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    neg_tail = z_arr < -10.0
    if np.any(neg_tail):
        t = -z_arr[neg_tail]
        out[neg_tail] = t + _laplace_cf_mills_minus_t(t)
    mid = ~neg_tail
    if np.any(mid):
        zm = z_arr[mid]
        denom = erfcx(-zm / _SQRT2)
        out[mid] = np.where(np.isfinite(denom) & (denom > 0.0), _SQRT_2_OVER_PI / denom, 0.0)
    return out


def mills_plus_z(z: np.ndarray | float) -> np.ndarray:
    """Compute z + lambda(z) without catastrophic cancellation when z < -10."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    neg_tail = z_arr < -10.0
    if np.any(neg_tail):
        out[neg_tail] = _laplace_cf_mills_minus_t(-z_arr[neg_tail])
    mid = ~neg_tail
    if np.any(mid):
        zm = z_arr[mid]
        out[mid] = zm + inv_mills_ratio(zm)
    return out


def _log_ndtr_stable(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    neg = z_arr < -10.0
    if np.any(neg):
        t = -z_arr[neg]
        out[neg] = -0.5 * t * t - _LOG_SQRT_2PI - np.log(t + _laplace_cf_mills_minus_t(t))
    mid = ~neg
    if np.any(mid):
        p = np.maximum(ndtr(z_arr[mid]), 1e-300)
        out[mid] = np.log(p)
    return out


def circular_tobit_nll(
    y: np.ndarray,
    gamma: np.ndarray,
    h: float,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
) -> float:
    """Olsen (gamma, h) two-sided Tobit negative log-likelihood in float64."""
    y_arr = np.asarray(y, dtype=np.float64)
    g_arr = np.asarray(gamma, dtype=np.float64)
    l_arr = np.broadcast_to(np.asarray(lower, dtype=np.float64), y_arr.shape)
    u_arr = np.broadcast_to(np.asarray(upper, dtype=np.float64), y_arr.shape)
    h_val = max(float(h), 1e-12)
    log_h = math.log(h_val)

    left = y_arr <= l_arr
    right = y_arr >= u_arr
    mid = ~(left | right)

    nll = np.zeros_like(y_arr, dtype=np.float64)
    if np.any(left):
        nll[left] = -_log_ndtr_stable(h_val * l_arr[left] - g_arr[left])
    if np.any(right):
        nll[right] = -_log_ndtr_stable(g_arr[right] - h_val * u_arr[right])
    if np.any(mid):
        r = h_val * y_arr[mid] - g_arr[mid]
        nll[mid] = 0.5 * r * r - log_h + _LOG_SQRT_2PI
    return float(np.sum(nll))


def circular_tobit_grad_hess(
    y: np.ndarray,
    gamma: np.ndarray,
    h: float,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact first and second derivatives wrt gamma for Olsen (gamma, h) Tobit NLL."""
    y_arr = np.asarray(y, dtype=np.float64)
    g_arr = np.asarray(gamma, dtype=np.float64)
    l_arr = np.broadcast_to(np.asarray(lower, dtype=np.float64), y_arr.shape)
    u_arr = np.broadcast_to(np.asarray(upper, dtype=np.float64), y_arr.shape)
    h_val = max(float(h), 1e-12)

    left = y_arr <= l_arr
    right = y_arr >= u_arr
    mid = ~(left | right)

    grad = np.zeros_like(y_arr, dtype=np.float64)
    hess = np.zeros_like(y_arr, dtype=np.float64)

    if np.any(left):
        zl = h_val * l_arr[left] - g_arr[left]
        lam = inv_mills_ratio(zl)
        grad[left] = lam
        hess[left] = np.maximum(lam * mills_plus_z(zl), 1e-300)

    if np.any(right):
        zr = g_arr[right] - h_val * u_arr[right]
        lam = inv_mills_ratio(zr)
        grad[right] = -lam
        hess[right] = np.maximum(lam * mills_plus_z(zr), 1e-300)

    if np.any(mid):
        grad[mid] = g_arr[mid] - h_val * y_arr[mid]
        hess[mid] = 1.0

    return grad, hess


def xgb_circular_tobit_obj(
    h: float,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
):
    """Return XGBoost custom objective(preds, dtrain) -> (grad, hess) in float64."""

    def _obj(preds: np.ndarray, dtrain: Any) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(dtrain.get_label(), dtype=np.float64)
        return circular_tobit_grad_hess(y, np.asarray(preds, dtype=np.float64), h, lower, upper)

    return _obj


def lgb_circular_tobit_obj(
    h: float,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
):
    """Return LightGBM custom objective(preds, train_data) -> (grad, hess) in float64."""

    def _obj(preds: np.ndarray, train_data: Any) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(train_data.get_label(), dtype=np.float64)
        return circular_tobit_grad_hess(y, np.asarray(preds, dtype=np.float64), h, lower, upper)

    return _obj


def _update_tau_newton(
    y: np.ndarray,
    gamma: np.ndarray,
    tau_init: float,
    lower: np.ndarray | float,
    upper: np.ndarray | float,
    steps: int = 5,
) -> float:
    """1D Newton + backtracking update on tau = ln(h), guarded by |I_0| >= 1."""
    y_arr = np.asarray(y, dtype=np.float64)
    l_arr = np.broadcast_to(np.asarray(lower, dtype=np.float64), y_arr.shape)
    u_arr = np.broadcast_to(np.asarray(upper, dtype=np.float64), y_arr.shape)
    mid = (y_arr > l_arr) & (y_arr < u_arr)
    if int(np.sum(mid)) < 1:
        return tau_init

    tau = float(np.clip(tau_init, -6.0, 6.0))
    eps = 1e-5
    for _ in range(steps):
        h_c = math.exp(tau)
        f0 = circular_tobit_nll(y_arr, gamma, h_c, l_arr, u_arr)
        fp = circular_tobit_nll(y_arr, gamma, math.exp(tau + eps), l_arr, u_arr)
        fm = circular_tobit_nll(y_arr, gamma, math.exp(tau - eps), l_arr, u_arr)
        g = (fp - fm) / (2.0 * eps)
        h2 = max((fp - 2.0 * f0 + fm) / (eps * eps), 1e-6)
        step = float(np.clip(-g / h2, -1.0, 1.0))
        alpha = 1.0
        while alpha >= 0.0625:
            cand = float(np.clip(tau + alpha * step, -6.0, 6.0))
            if circular_tobit_nll(y_arr, gamma, math.exp(cand), l_arr, u_arr) <= f0:
                tau = cand
                break
            alpha *= 0.5
    return tau


def expected_power_bounded(
    gamma: np.ndarray,
    h: float,
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Closed-form Tobit conditional expectation E[Y | X] clamped strictly to [L_i, U_i]."""
    g_arr = np.asarray(gamma, dtype=np.float64)
    l_arr = np.broadcast_to(np.asarray(lower, dtype=np.float64), g_arr.shape)
    u_arr = np.broadcast_to(np.asarray(upper, dtype=np.float64), g_arr.shape)
    h_val = max(float(h), 1e-12)
    mu = g_arr / h_val
    sigma = 1.0 / h_val
    a = (l_arr - mu) / sigma
    b = (u_arr - mu) / sigma
    pa = ndtr(a)
    pb = ndtr(b)
    phi_a = np.exp(-0.5 * a * a - _LOG_SQRT_2PI)
    phi_b = np.exp(-0.5 * b * b - _LOG_SQRT_2PI)
    exp_y = l_arr * pa + mu * (pb - pa) + sigma * (phi_a - phi_b) + u_arr * (1.0 - pb)
    return np.clip(exp_y, l_arr, u_arr)


def fit_circular_tobit_bca(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    backend: str = "xgboost",
    lower: np.ndarray | float = 0.0,
    upper: np.ndarray | float = 1.0,
    bca_rounds: int = 3,
    trees_per_round: int = 25,
    seed: int = 42,
) -> tuple[Any, float]:
    """Block Coordinate Ascent alternating tree updates with scalar tau = ln(h) (local optimum)."""
    x_arr = np.asarray(x_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.float64)
    tau = 0.0
    h = math.exp(tau)
    booster: Any = None

    if backend == "xgboost":
        import xgboost as xgb

        dtrain = xgb.DMatrix(x_arr, label=y_arr)
        params = {"max_depth": 4, "eta": 0.1, "seed": seed, "nthread": 1, "base_score": 0.5}
        for _ in range(bca_rounds):
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=trees_per_round,
                obj=xgb_circular_tobit_obj(h, lower, upper),
                xgb_model=booster,
            )
            gamma = np.asarray(booster.predict(dtrain), dtype=np.float64)
            tau = _update_tau_newton(y_arr, gamma, tau, lower, upper)
            h = math.exp(tau)
        return booster, h

    if backend == "lightgbm":
        import lightgbm as lgb

        params = {
            "max_depth": 4,
            "learning_rate": 0.1,
            "seed": seed,
            "num_threads": 1,
            "verbose": -1,
            "objective": lgb_circular_tobit_obj(h, lower, upper),
        }
        dtrain = lgb.Dataset(x_arr, label=y_arr, free_raw_data=False)
        for _ in range(bca_rounds):
            params["objective"] = lgb_circular_tobit_obj(h, lower, upper)
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=trees_per_round,
                init_model=booster,
            )
            gamma = np.asarray(booster.predict(x_arr), dtype=np.float64)
            tau = _update_tau_newton(y_arr, gamma, tau, lower, upper)
            h = math.exp(tau)
        return booster, h

    raise ValueError(f"Unsupported GBDT backend for Circular-Tobit: {backend}")
