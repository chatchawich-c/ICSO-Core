"""Unit tests for Born-Hermite density, O(M) R_smooth, tangent VJP, and Fisher-Rao step."""

from __future__ import annotations

import numpy as np
import pytest

from icso_ml.objectives.born_hermite import (
    born_density,
    born_nll_and_vjp_w,
    fisher_rao_natural_step,
    hermite_basis,
    r_smooth,
)

SEED = 42


def test_hermite_orthonormality_and_energy_identity_eps0() -> None:
    z = np.linspace(-10.0, 10.0, 20001, dtype=np.float64)
    dz = float(z[1] - z[0])
    rng = np.random.default_rng(SEED)
    w = rng.normal(size=6)
    c = w / np.linalg.norm(w)

    # Basis orthonormality
    basis = hermite_basis(z, len(c) - 1)
    gram = (basis.T @ basis) * dz
    assert np.allclose(gram, np.eye(len(c)), atol=1e-6)

    # Born density normalization and <Z^2> + R_smooth(c) = 2 * N_bar + 1 at eps=0
    p0 = born_density(z, c, eps=0.0)
    assert float(np.sum(p0) * dz) == pytest.approx(1.0, abs=1e-6)

    ez2 = float(np.sum((z * z) * p0) * dz)
    k = np.arange(len(c), dtype=np.float64)
    n_bar = float(np.sum(k * (c * c)))
    rs = r_smooth(c)
    assert ez2 + rs == pytest.approx(2.0 * n_bar + 1.0, abs=1e-6)


def test_nll_vjp_finite_difference_and_tangent_orthogonality() -> None:
    rng = np.random.default_rng(SEED)
    z = rng.normal(loc=0.2, scale=0.8, size=64)
    w = rng.normal(size=5) * 1.7
    c = w / np.linalg.norm(w)

    for eps in (1e-12, 0.0):
        for lam in (0.0, 0.35):
            loss, g_w = born_nll_and_vjp_w(z, w, lam_smooth=lam, eps=eps)
            assert np.isfinite(loss)
            # Tangent-space orthogonality: c^T grad_w = 0
            assert abs(float(np.dot(g_w, c))) < 1e-11

            fd = np.zeros_like(w)
            h = 1e-6
            for i in range(len(w)):
                wp = w.copy()
                wm = w.copy()
                wp[i] += h
                wm[i] -= h
                lp, _ = born_nll_and_vjp_w(z, wp, lam_smooth=lam, eps=eps)
                lm, _ = born_nll_and_vjp_w(z, wm, lam_smooth=lam, eps=eps)
                fd[i] = (lp - lm) / (2.0 * h)
            assert np.allclose(g_w, fd, rtol=1e-4, atol=1e-5)


def test_rsmooth_tangent_projection_formula_and_fisher_rao_step() -> None:
    rng = np.random.default_rng(SEED)
    w = rng.normal(size=7) * 2.3
    norm_w = float(np.linalg.norm(w))
    c = w / norm_w
    m = len(c)

    # Pure R_smooth gradient via homogeneity: c^T grad_c R_smooth(c) = 2 * R_smooth(c)
    k = np.arange(m, dtype=np.float64)
    g_c = 2.0 * (k + 0.5) * c
    idx = np.arange(m - 2, dtype=np.float64)
    w_off = np.sqrt((idx + 1.0) * (idx + 2.0))
    g_c[:-2] -= w_off * c[2:]
    g_c[2:] -= w_off * c[:-2]

    rs = r_smooth(c)
    assert float(np.dot(g_c, c)) == pytest.approx(2.0 * rs, abs=1e-12)
    g_w_expected = (g_c - 2.0 * rs * c) / norm_w
    assert abs(float(np.dot(g_w_expected, c))) < 1e-12

    # Fisher-Rao geodesic step stays on the unit sphere and reduces loss
    z = rng.normal(loc=-0.1, scale=0.9, size=48)
    loss0, g_w = born_nll_and_vjp_w(z, w, lam_smooth=0.1, eps=1e-12)
    c_next = fisher_rao_natural_step(w, g_w, lr=0.05)
    assert float(np.linalg.norm(c_next)) == pytest.approx(1.0, abs=1e-12)
    loss1, _ = born_nll_and_vjp_w(z, c_next, lam_smooth=0.1, eps=1e-12)
    assert loss1 < loss0
