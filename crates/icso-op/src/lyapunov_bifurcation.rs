// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]
//! Paper 81: Online SINDy Jacobian, Small-Dim Lyapunov Solver (`d <= 8`), Stability Margin & Safe Projection (`#![no_std]`, Zero-Heap).

use core_ops::math_special::cholesky_small;
use core_ops::{CoreOpsError, SafeProjection};
use icso_core::IcsoError;

pub const MAX_D: usize = 8;
const MAX_SYM: usize = MAX_D * (MAX_D + 1) / 2; // 36

#[inline]
pub fn map_ops_err(e: CoreOpsError) -> IcsoError {
    match e {
        CoreOpsError::InvalidDimension | CoreOpsError::BufferTooSmall => {
            IcsoError::InvalidDimension
        }
        CoreOpsError::NonHurwitz | CoreOpsError::SingularMatrix => IcsoError::SingularMatrix,
        CoreOpsError::NonConvergence => IcsoError::NonConvergence,
        CoreOpsError::InvalidConfig => IcsoError::InvalidConfig,
        CoreOpsError::NumericalInstability => IcsoError::NumericalInstability,
    }
}

/// Zero-Heap online normalized least-squares Jacobian estimator `dx/dt ~ A x` (`d <= 8`).
#[derive(Clone, Copy, Debug)]
pub struct OnlineSindyJacobian {
    pub dim: usize,
    pub forgetting: f64,
    a_mat: [f64; MAX_D * MAX_D],
}

impl OnlineSindyJacobian {
    pub fn new(dim: usize, forgetting: f64) -> Result<Self, IcsoError> {
        if dim == 0 || dim > MAX_D || !(0.0 < forgetting && forgetting <= 1.0) {
            return Err(IcsoError::InvalidConfig);
        }
        let mut a_mat = [0.0_f64; MAX_D * MAX_D];
        for i in 0..dim {
            a_mat[i * dim + i] = -1.0;
        }
        Ok(Self {
            dim,
            forgetting,
            a_mat,
        })
    }

    pub fn set_jacobian(&mut self, a: &[f64]) -> Result<(), IcsoError> {
        let need = self.dim * self.dim;
        if a.len() != need {
            return Err(IcsoError::InvalidDimension);
        }
        for &v in a {
            if !v.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
        }
        self.a_mat[..need].copy_from_slice(a);
        Ok(())
    }

    /// Update estimated Jacobian online from pair `(x, dx_dt)` in `O(d^2)` without heap.
    pub fn update_pair(&mut self, x: &[f64], dx_dt: &[f64]) -> Result<(), IcsoError> {
        let d = self.dim;
        if x.len() != d || dx_dt.len() != d {
            return Err(IcsoError::InvalidDimension);
        }
        let mut norm2 = 1.0_f64;
        for j in 0..d {
            if !x[j].is_finite() || !dx_dt[j].is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
            norm2 += x[j] * x[j];
        }
        let lr = (1.0 - self.forgetting).clamp(0.01, 0.5) / norm2;
        for i in 0..d {
            let mut pred = 0.0_f64;
            for j in 0..d {
                pred += self.a_mat[i * d + j] * x[j];
            }
            let err = dx_dt[i] - pred;
            for j in 0..d {
                self.a_mat[i * d + j] += lr * err * x[j];
            }
        }
        Ok(())
    }

    #[inline]
    pub fn jacobian_slice(&self) -> &[f64] {
        &self.a_mat[..(self.dim * self.dim)]
    }
}

#[inline]
fn sym_idx(r: usize, c: usize, d: usize) -> usize {
    let (i, j) = if r <= c { (r, c) } else { (c, r) };
    // Row i starts at i*d - i*(i-1)/2
    i * d - (i * i.saturating_sub(1)) / 2 + (j - i)
}

/// Solve continuous Lyapunov equation `A^T P + P A = -Q` on stack (`d <= 8`).
/// Returns `Err(CoreOpsError::NonHurwitz)` if singular or `P` is not SPD.
pub fn solve_lyapunov_small(
    a_row_major: &[f64],
    q_row_major: &[f64],
    d: usize,
    p_out: &mut [f64],
) -> Result<(), CoreOpsError> {
    if d == 0 || d > MAX_D || a_row_major.len() != d * d || q_row_major.len() != d * d {
        return Err(CoreOpsError::InvalidDimension);
    }
    if p_out.len() < d * d {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let m = d * (d + 1) / 2;
    let mut mat = [0.0_f64; MAX_SYM * MAX_SYM];
    let mut rhs = [0.0_f64; MAX_SYM];

    // Assemble (A^T P + P A)_{r, c} = sum_s (A_{s,r} P_{s,c} + P_{r,s} A_{s,c}) = -Q_{r,c}
    for r in 0..d {
        for c in r..d {
            let row_eq = sym_idx(r, c, d);
            rhs[row_eq] = -0.5 * (q_row_major[r * d + c] + q_row_major[c * d + r]);
            for s in 0..d {
                let col1 = sym_idx(s, c, d);
                mat[row_eq * m + col1] += a_row_major[s * d + r];
                let col2 = sym_idx(r, s, d);
                mat[row_eq * m + col2] += a_row_major[s * d + c];
            }
        }
    }

    // Gaussian elimination with partial pivoting on m x m system (m <= 36)
    for k in 0..m {
        let mut piv_row = k;
        let mut piv_val = libm::fabs(mat[k * m + k]);
        for i in (k + 1)..m {
            let val = libm::fabs(mat[i * m + k]);
            if val > piv_val {
                piv_val = val;
                piv_row = i;
            }
        }
        if !piv_val.is_finite() || piv_val <= 1e-12 {
            return Err(CoreOpsError::NonHurwitz);
        }
        if piv_row != k {
            for j in k..m {
                mat.swap(k * m + j, piv_row * m + j);
            }
            rhs.swap(k, piv_row);
        }
        let diag = mat[k * m + k];
        for i in (k + 1)..m {
            let factor = mat[i * m + k] / diag;
            if factor != 0.0 {
                for j in k..m {
                    mat[i * m + j] -= factor * mat[k * m + j];
                }
                rhs[i] -= factor * rhs[k];
            }
        }
    }

    let mut sol = [0.0_f64; MAX_SYM];
    for i in (0..m).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..m {
            acc -= mat[i * m + j] * sol[j];
        }
        sol[i] = acc / mat[i * m + i];
        if !sol[i].is_finite() {
            return Err(CoreOpsError::NonHurwitz);
        }
    }

    for r in 0..d {
        for c in r..d {
            let v = sol[sym_idx(r, c, d)];
            p_out[r * d + c] = v;
            p_out[c * d + r] = v;
        }
    }

    // Verify P is strictly SPD
    let mut chol = [0.0_f64; MAX_D * MAX_D];
    chol[..d * d].copy_from_slice(&p_out[..d * d]);
    cholesky_small(&mut chol, d).map_err(|_| CoreOpsError::NonHurwitz)?;
    Ok(())
}

/// Compute exact exponential decay margin `gamma` where `dV/dt <= -2 * gamma * V(x)` for all `x`.
pub fn lyapunov_margin(
    a_row_major: &[f64],
    p_row_major: &[f64],
    d: usize,
) -> Result<f64, CoreOpsError> {
    if d == 0 || d > MAX_D || a_row_major.len() != d * d || p_row_major.len() != d * d {
        return Err(CoreOpsError::InvalidDimension);
    }
    let mut chol = [0.0_f64; MAX_D * MAX_D];
    chol[..d * d].copy_from_slice(p_row_major);
    cholesky_small(&mut chol, d).map_err(|_| CoreOpsError::NonHurwitz)?;

    // R = -(A^T P + P A)
    let mut r_mat = [0.0_f64; MAX_D * MAX_D];
    for i in 0..d {
        for j in i..d {
            let mut sum = 0.0_f64;
            for k in 0..d {
                sum -= a_row_major[k * d + i] * p_row_major[k * d + j]
                    + p_row_major[i * d + k] * a_row_major[k * d + j];
            }
            r_mat[i * d + j] = sum;
            r_mat[j * d + i] = sum;
        }
    }

    // Transform M = L^{-1} R L^{-T}: first solve L Y = R column-wise
    let mut y = [0.0_f64; MAX_D * MAX_D];
    for col in 0..d {
        for row in 0..d {
            let mut s = r_mat[row * d + col];
            for k in 0..row {
                s -= chol[row * d + k] * y[k * d + col];
            }
            y[row * d + col] = s / chol[row * d + row];
        }
    }
    // Solve L M = Y^T column-wise (M symmetric since R symmetric)
    let mut m_sym = [0.0_f64; MAX_D * MAX_D];
    for col in 0..d {
        for row in 0..d {
            let mut s = y[col * d + row];
            for k in 0..row {
                s -= chol[row * d + k] * m_sym[k * d + col];
            }
            m_sym[row * d + col] = s / chol[row * d + row];
        }
    }
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = 0.5 * (m_sym[i * d + j] + m_sym[j * d + i]);
            m_sym[i * d + j] = avg;
            m_sym[j * d + i] = avg;
        }
    }

    // Cyclic Jacobi eigensolver on d x d symmetric matrix M
    for _ in 0..24 {
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = m_sym[p * d + q];
                if libm::fabs(apq) < 1e-14 {
                    continue;
                }
                let app = m_sym[p * d + p];
                let aqq = m_sym[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + libm::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / libm::sqrt(1.0 + t * t);
                let s = t * c;
                m_sym[p * d + p] = app - t * apq;
                m_sym[q * d + q] = aqq + t * apq;
                m_sym[p * d + q] = 0.0;
                m_sym[q * d + p] = 0.0;
                for r in 0..d {
                    if r != p && r != q {
                        let arp = m_sym[r * d + p];
                        let arq = m_sym[r * d + q];
                        m_sym[r * d + p] = c * arp - s * arq;
                        m_sym[p * d + r] = m_sym[r * d + p];
                        m_sym[r * d + q] = s * arp + c * arq;
                        m_sym[q * d + r] = m_sym[r * d + q];
                    }
                }
            }
        }
    }

    let mut min_eig = m_sym[0];
    for i in 1..d {
        if m_sym[i * d + i] < min_eig {
            min_eig = m_sym[i * d + i];
        }
    }
    let gamma = 0.5 * min_eig;
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(CoreOpsError::NonHurwitz);
    }
    Ok(gamma)
}

/// Exact half-space bifurcation safety projector enforcing `dV/dt <= -2 * gamma_req * V(x) - eps_fp`.
pub struct BifurcationSafeProjector<'a> {
    pub state_x: &'a [f64],
    pub a_mat: &'a [f64],
    pub p_mat: &'a [f64],
    pub dim: usize,
    pub gamma_req: f64,
}

impl<'a> SafeProjection for BifurcationSafeProjector<'a> {
    fn project_in_place(
        &self,
        u_nom: &[f64],
        eps_fp: f64,
        u_out: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let d = self.dim;
        if d == 0
            || d > MAX_D
            || self.state_x.len() != d
            || self.a_mat.len() != d * d
            || self.p_mat.len() != d * d
            || u_nom.len() != d
            || u_out.len() != d
        {
            return Err(CoreOpsError::InvalidDimension);
        }
        if !self.gamma_req.is_finite()
            || self.gamma_req < 0.0
            || !eps_fp.is_finite()
            || eps_fp < 0.0
        {
            return Err(CoreOpsError::InvalidConfig);
        }

        let mut g = [0.0_f64; MAX_D];
        let mut ax = [0.0_f64; MAX_D];
        let mut v_val = 0.0_f64;
        for i in 0..d {
            let mut px = 0.0_f64;
            let mut f_i = 0.0_f64;
            for j in 0..d {
                px += self.p_mat[i * d + j] * self.state_x[j];
                f_i += self.a_mat[i * d + j] * self.state_x[j];
            }
            g[i] = 2.0 * px;
            ax[i] = f_i;
            v_val += self.state_x[i] * px;
        }

        let mut g_norm2 = 0.0_f64;
        let mut g_dot_ax = 0.0_f64;
        let mut g_dot_u = 0.0_f64;
        for i in 0..d {
            g_norm2 += g[i] * g[i];
            g_dot_ax += g[i] * ax[i];
            g_dot_u += g[i] * u_nom[i];
        }

        u_out.copy_from_slice(u_nom);
        if g_norm2 <= 1e-24 {
            return Ok(());
        }

        let rhs = -2.0 * self.gamma_req * v_val - g_dot_ax - eps_fp;
        if g_dot_u > rhs {
            let alpha = (g_dot_u - rhs) / g_norm2;
            for i in 0..d {
                u_out[i] -= alpha * g[i];
            }
        }
        Ok(())
    }
}

/// Convenience `f32` wrapper projecting nominal control `u_nom` into the certified Lyapunov half-space.
pub fn project_bifurcation_safe_f32(
    state_x: &[f32],
    a_mat: &[f32],
    p_mat: &[f32],
    u_nom: &[f32],
    gamma_req: f32,
    eps_fp: f32,
    u_out: &mut [f32],
) -> Result<(), IcsoError> {
    let d = state_x.len();
    if d == 0 || d > MAX_D || a_mat.len() != d * d || p_mat.len() != d * d || u_nom.len() != d {
        return Err(IcsoError::InvalidDimension);
    }
    if u_out.len() != d {
        return Err(IcsoError::InvalidDimension);
    }
    let mut x64 = [0.0_f64; MAX_D];
    let mut a64 = [0.0_f64; MAX_D * MAX_D];
    let mut p64 = [0.0_f64; MAX_D * MAX_D];
    let mut u64 = [0.0_f64; MAX_D];
    let mut o64 = [0.0_f64; MAX_D];
    for i in 0..d {
        x64[i] = state_x[i] as f64;
        u64[i] = u_nom[i] as f64;
    }
    for i in 0..(d * d) {
        a64[i] = a_mat[i] as f64;
        p64[i] = p_mat[i] as f64;
    }
    let proj = BifurcationSafeProjector {
        state_x: &x64[..d],
        a_mat: &a64[..(d * d)],
        p_mat: &p64[..(d * d)],
        dim: d,
        gamma_req: gamma_req as f64,
    };
    proj.project_in_place(&u64[..d], eps_fp as f64, &mut o64[..d])
        .map_err(map_ops_err)?;
    for i in 0..d {
        u_out[i] = o64[i] as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dim_stability(d: usize) {
        let mut a = [0.0_f64; MAX_D * MAX_D];
        let mut q = [0.0_f64; MAX_D * MAX_D];
        for i in 0..d {
            a[i * d + i] = -2.0 - 0.3 * (i as f64);
            if i + 1 < d {
                a[i * d + (i + 1)] = 0.5;
                a[(i + 1) * d + i] = -0.2;
            }
            q[i * d + i] = 1.0;
        }
        let mut p = [0.0_f64; MAX_D * MAX_D];
        solve_lyapunov_small(&a[..(d * d)], &q[..(d * d)], d, &mut p[..(d * d)]).unwrap();
        let gamma = lyapunov_margin(&a[..(d * d)], &p[..(d * d)], d).unwrap();
        assert!(gamma > 0.5, "dim={d} margin={gamma}");

        // Check dV/dt <= -2 * gamma_req * V(x) after SafeProjection on adversarial u_nom
        let mut x = [0.0_f64; MAX_D];
        let mut u_nom = [0.0_f64; MAX_D];
        let mut u_out = [0.0_f64; MAX_D];
        for i in 0..d {
            x[i] = ((i as f64) + 1.0) * 0.4;
            u_nom[i] = 5.0 * x[i]; // destabilizing kick
        }
        let gamma_req = gamma + 0.5;
        let proj = BifurcationSafeProjector {
            state_x: &x[..d],
            a_mat: &a[..(d * d)],
            p_mat: &p[..(d * d)],
            dim: d,
            gamma_req,
        };
        proj.project_in_place(&u_nom[..d], 1e-6, &mut u_out[..d])
            .unwrap();

        let mut v_val = 0.0_f64;
        let mut v_dot = 0.0_f64;
        for i in 0..d {
            let mut px = 0.0_f64;
            let mut ax_plus_u = u_out[i];
            for j in 0..d {
                px += p[i * d + j] * x[j];
                ax_plus_u += a[i * d + j] * x[j];
            }
            v_val += x[i] * px;
            v_dot += 2.0 * px * ax_plus_u;
        }
        assert!(
            v_dot <= -2.0 * gamma_req * v_val + 1e-10,
            "d={d}: v_dot={v_dot} > rhs={}",
            -2.0 * gamma_req * v_val
        );
    }

    #[test]
    fn lyapunov_verified_d2_d4_d8_and_rejects_unstable() {
        test_dim_stability(2);
        test_dim_stability(4);
        test_dim_stability(8);

        // Unstable system eigenvalue +1.0 must be rejected as NonHurwitz
        let unstable_a = [1.0, 0.2, 0.0, -0.5];
        let q = [1.0, 0.0, 0.0, 1.0];
        let mut p = [0.0; 4];
        assert_eq!(
            solve_lyapunov_small(&unstable_a, &q, 2, &mut p),
            Err(CoreOpsError::NonHurwitz)
        );
    }

    #[test]
    fn sindy_online_jacobian_tracks_linear_system() {
        let mut sindy = OnlineSindyJacobian::new(2, 0.9).unwrap();
        let true_a = [-1.5, 0.4, -0.3, -2.0];
        for t in 0..120 {
            let x = [libm::cos(0.3 * (t as f64)), libm::sin(0.5 * (t as f64))];
            let dx = [
                true_a[0] * x[0] + true_a[1] * x[1],
                true_a[2] * x[0] + true_a[3] * x[1],
            ];
            sindy.update_pair(&x, &dx).unwrap();
        }
        let est = sindy.jacobian_slice();
        for k in 0..4 {
            assert!((est[k] - true_a[k]).abs() < 0.15);
        }
    }
}
