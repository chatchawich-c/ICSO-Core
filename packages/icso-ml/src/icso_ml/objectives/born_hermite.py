"""Born-Hermite & Fisher-Arrhenius: Born-Hermite Density, O(M) R_smooth, Tangent VJP, and Fisher-Rao Step."""

from __future__ import annotations

import math

import numpy as np

_PI_INV_QUARTER = math.pi ** (-0.25)


def hermite_basis(z: np.ndarray, order: int) -> np.ndarray:
    """Normalized physicist Hermite functions h_0..h_order via 3-term recurrence."""
    z_arr = np.asarray(z, dtype=np.float64)
    n = z_arr.shape[0]
    out = np.zeros((n, order + 1), dtype=np.float64)
    out[:, 0] = _PI_INV_QUARTER * np.exp(-0.5 * z_arr * z_arr)
    if order >= 1:
        out[:, 1] = math.sqrt(2.0) * z_arr * out[:, 0]
    for k in range(1, order):
        c1 = math.sqrt(2.0 / float(k + 1))
        c2 = math.sqrt(float(k) / float(k + 1))
        out[:, k + 1] = c1 * z_arr * out[:, k] - c2 * out[:, k - 1]
    return out


def born_density(z: np.ndarray, c: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Born rule density p(z) = |psi(z)|^2 + eps."""
    c_arr = np.asarray(c, dtype=np.float64)
    basis = hermite_basis(z, len(c_arr) - 1)
    psi = basis @ c_arr
    return psi * psi + float(eps)


def r_smooth(c: np.ndarray) -> float:
    """O(M) kinetic smoothness penalty R_smooth(c) = <psi, -d^2/dz^2 psi>."""
    c_arr = np.asarray(c, dtype=np.float64)
    m = len(c_arr)
    k = np.arange(m, dtype=np.float64)
    diag = float(np.sum((k + 0.5) * (c_arr * c_arr)))
    off = 0.0
    if m >= 3:
        idx = np.arange(m - 2, dtype=np.float64)
        off = float(np.sum(np.sqrt((idx + 1.0) * (idx + 2.0)) * c_arr[:-2] * c_arr[2:]))
    return diag - off


def born_nll(z: np.ndarray, c: np.ndarray, eps: float = 1e-12) -> float:
    """Mean negative log-likelihood under Born-Hermite density."""
    return float(-np.mean(np.log(born_density(z, c, eps=eps))))


def born_nll_and_vjp_w(
    z: np.ndarray,
    w: np.ndarray,
    lam_smooth: float = 0.0,
    eps: float = 1e-12,
) -> tuple[float, np.ndarray]:
    """Compute NLL + lam_smooth * R_smooth(c) and tangent-projected VJP wrt unnormalized w."""
    w_arr = np.asarray(w, dtype=np.float64)
    norm_w = max(float(np.linalg.norm(w_arr)), 1e-15)
    c = w_arr / norm_w
    m = len(c)

    basis = hermite_basis(z, m - 1)
    psi = basis @ c
    prob = psi * psi + float(eps)
    nll = float(-np.mean(np.log(prob)))
    loss = nll + float(lam_smooth) * r_smooth(c)

    # d(NLL)/dc = -(2 / N) * sum_i (psi_i / prob_i) * basis_i
    g_c = -(2.0 / float(len(psi))) * (basis.T @ (psi / prob))

    if lam_smooth != 0.0:
        k = np.arange(m, dtype=np.float64)
        g_smooth = 2.0 * (k + 0.5) * c
        if m >= 3:
            idx = np.arange(m - 2, dtype=np.float64)
            w_off = np.sqrt((idx + 1.0) * (idx + 2.0))
            g_smooth[:-2] -= w_off * c[2:]
            g_smooth[2:] -= w_off * c[:-2]
        g_c = g_c + float(lam_smooth) * g_smooth

    # Tangent projection onto unit sphere: grad_w = (g_c - (g_c^T c) c) / ||w||
    g_w = (g_c - float(np.dot(g_c, c)) * c) / norm_w
    return loss, g_w


def fisher_rao_natural_step(w: np.ndarray, grad_w: np.ndarray, lr: float = 0.05) -> np.ndarray:
    """Fisher-Arrhenius: Geodesic retraction step on the unit-sphere Fisher-Rao manifold."""
    w_arr = np.asarray(w, dtype=np.float64)
    c = w_arr / max(float(np.linalg.norm(w_arr)), 1e-15)
    v = -float(lr) * (grad_w - float(np.dot(grad_w, c)) * c)
    nv = float(np.linalg.norm(v))
    if nv < 1e-15:
        return c
    return math.cos(nv) * c + math.sin(nv) * (v / nv)
