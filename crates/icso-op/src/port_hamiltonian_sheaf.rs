// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::needless_range_loop)]
//! Paper 84a: Discrete-Gradient Average Vector Field (AVF) Port-Hamiltonian Sheaf Integrator (`#![no_std]`, Zero-Heap).
//!
//! Preserves discrete energy balance `H(z_{k+1}) - H(z_k) = dt * grad_bar^T (-R grad_bar + B u_k)`
//! and Casimir invariants `C(z) = c^T z` to machine precision across `10^5` steps.

use core_ops::{CoreOpsError, DiscreteGradientPhOp};
use icso_core::IcsoError;

pub const PH_MAX_D: usize = 8;

/// Port-Hamiltonian system `(J, R, B, M)` on state dimension `dim <= 8`
/// with Hamiltonian `H(z) = 0.5 * z^T M z + 0.25 * k4 * sum_i z_i^4`.
#[derive(Clone, Copy, Debug)]
pub struct DiscreteGradientPhSheaf<'a> {
    pub dim: usize,
    pub m_inputs: usize,
    pub j_mat: &'a [f64], // dim x dim skew-symmetric (J = -J^T)
    pub r_mat: &'a [f64], // dim x dim PSD damping
    pub b_mat: &'a [f64], // dim x m_inputs port matrix
    pub m_mat: &'a [f64], // dim x dim SPD Hamiltonian quadratic matrix
    pub k4_quartic: f64,  // optional quartic anharmonic stiffness >= 0
}

impl<'a> DiscreteGradientPhSheaf<'a> {
    #[inline]
    fn grad_h(&self, z: &[f64], out: &mut [f64]) {
        let d = self.dim;
        for i in 0..d {
            let mut s = self.k4_quartic * z[i] * z[i] * z[i];
            for j in 0..d {
                s += self.m_mat[i * d + j] * z[j];
            }
            out[i] = s;
        }
    }

    /// 2-point Gauss-Legendre Average Vector Field discrete gradient
    /// `integral_0^1 grad H((1-tau) z0 + tau z1) dtau` (exact for degree <= 4 Hamiltonians).
    #[inline]
    fn avf_grad(&self, z0: &[f64], z1: &[f64], out: &mut [f64]) {
        let d = self.dim;
        let inv_2sqrt3 = 0.288_675_134_594_812_87_f64;
        let t1 = 0.5 - inv_2sqrt3;
        let t2 = 0.5 + inv_2sqrt3;
        let mut p1 = [0.0_f64; PH_MAX_D];
        let mut p2 = [0.0_f64; PH_MAX_D];
        let mut g1 = [0.0_f64; PH_MAX_D];
        let mut g2 = [0.0_f64; PH_MAX_D];
        for i in 0..d {
            p1[i] = (1.0 - t1) * z0[i] + t1 * z1[i];
            p2[i] = (1.0 - t2) * z0[i] + t2 * z1[i];
        }
        self.grad_h(&p1[..d], &mut g1[..d]);
        self.grad_h(&p2[..d], &mut g2[..d]);
        for i in 0..d {
            out[i] = 0.5 * (g1[i] + g2[i]);
        }
    }

    /// Compute discrete energy balance residual `(H(z_next) - H(z_k)) - dt * g_bar^T(-R g_bar + B u_k)`.
    pub fn energy_balance(
        &self,
        z_k: &[f64],
        z_next: &[f64],
        u_k: &[f64],
        dt: f64,
    ) -> Result<f64, CoreOpsError> {
        let d = self.dim;
        if z_k.len() != d || z_next.len() != d || u_k.len() != self.m_inputs || d > PH_MAX_D {
            return Err(CoreOpsError::InvalidDimension);
        }
        let mut g_bar = [0.0_f64; PH_MAX_D];
        self.avf_grad(z_k, z_next, &mut g_bar[..d]);
        let mut rhs_power = 0.0_f64;
        for i in 0..d {
            let mut net_i = 0.0_f64;
            for j in 0..d {
                net_i -= self.r_mat[i * d + j] * g_bar[j];
            }
            for j in 0..self.m_inputs {
                net_i += self.b_mat[i * self.m_inputs + j] * u_k[j];
            }
            rhs_power += g_bar[i] * net_i;
        }
        let dh = self.energy(z_next) - self.energy(z_k);
        Ok(dh - dt * rhs_power)
    }

    /// Compute Casimir residual `|c^T (z_next - z_k)|`.
    pub fn casimir_residual(&self, c_vec: &[f64], z_k: &[f64], z_next: &[f64]) -> f64 {
        let d = self.dim.min(c_vec.len()).min(z_k.len()).min(z_next.len());
        let mut diff = 0.0_f64;
        for i in 0..d {
            diff += c_vec[i] * (z_next[i] - z_k[i]);
        }
        libm::fabs(diff)
    }
}

impl<'a> DiscreteGradientPhOp for DiscreteGradientPhSheaf<'a> {
    fn energy(&self, z: &[f64]) -> f64 {
        let d = self.dim;
        if d == 0 || d > PH_MAX_D || z.len() != d || self.m_mat.len() != d * d {
            return 0.0;
        }
        let mut h = 0.0_f64;
        for i in 0..d {
            let mut row_dot = 0.0_f64;
            for j in 0..d {
                row_dot += self.m_mat[i * d + j] * z[j];
            }
            h += 0.5 * z[i] * row_dot + 0.25 * self.k4_quartic * (z[i] * z[i]) * (z[i] * z[i]);
        }
        h
    }

    fn step_avf(
        &self,
        z_k: &[f64],
        u_k: &[f64],
        dt: f64,
        z_next: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let d = self.dim;
        if d == 0
            || d > PH_MAX_D
            || z_k.len() != d
            || z_next.len() != d
            || u_k.len() != self.m_inputs
            || self.j_mat.len() != d * d
            || self.r_mat.len() != d * d
            || self.m_mat.len() != d * d
            || self.b_mat.len() != d * self.m_inputs
        {
            return Err(CoreOpsError::InvalidDimension);
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(CoreOpsError::InvalidConfig);
        }
        if scratch.len() < 2 * d {
            return Err(CoreOpsError::BufferTooSmall);
        }

        let (g_bar, bu) = scratch.split_at_mut(d);
        let bu = &mut bu[..d];
        for i in 0..d {
            if !z_k[i].is_finite() {
                return Err(CoreOpsError::NumericalInstability);
            }
            let mut s = 0.0_f64;
            for j in 0..self.m_inputs {
                s += self.b_mat[i * self.m_inputs + j] * u_k[j];
            }
            bu[i] = s;
        }

        z_next.copy_from_slice(z_k);
        for _ in 0..20 {
            self.avf_grad(z_k, z_next, g_bar);
            let mut max_delta = 0.0_f64;
            for i in 0..d {
                let mut rhs_i = bu[i];
                for j in 0..d {
                    rhs_i += (self.j_mat[i * d + j] - self.r_mat[i * d + j]) * g_bar[j];
                }
                let cand = z_k[i] + dt * rhs_i;
                let diff = libm::fabs(cand - z_next[i]);
                if diff > max_delta {
                    max_delta = diff;
                }
                z_next[i] = cand;
            }
            if max_delta < 1e-15 {
                break;
            }
        }
        Ok(())
    }
}

/// `f32` harmonic-sheaf Port-Hamiltonian single-step helper (`M = I`, `R = r*I`).
pub fn step_ph_avf_f32(
    z_k: &[f32],
    j_mat: &[f32],
    r_diag: f32,
    dt: f32,
    z_next: &mut [f32],
) -> Result<(f64, f64), IcsoError> {
    let d = z_k.len();
    if d == 0 || d > PH_MAX_D || z_next.len() != d || j_mat.len() != d * d {
        return Err(IcsoError::InvalidDimension);
    }
    let mut z64 = [0.0_f64; PH_MAX_D];
    let mut zn64 = [0.0_f64; PH_MAX_D];
    let mut j64 = [0.0_f64; PH_MAX_D * PH_MAX_D];
    let mut r64 = [0.0_f64; PH_MAX_D * PH_MAX_D];
    let mut m64 = [0.0_f64; PH_MAX_D * PH_MAX_D];
    for i in 0..d {
        z64[i] = z_k[i] as f64;
        r64[i * d + i] = (r_diag as f64).max(0.0);
        m64[i * d + i] = 1.0;
    }
    for i in 0..(d * d) {
        j64[i] = j_mat[i] as f64;
    }
    let op = DiscreteGradientPhSheaf {
        dim: d,
        m_inputs: 0,
        j_mat: &j64[..(d * d)],
        r_mat: &r64[..(d * d)],
        b_mat: &[],
        m_mat: &m64[..(d * d)],
        k4_quartic: 0.0,
    };
    let mut scr = [0.0_f64; 2 * PH_MAX_D];
    op.step_avf(
        &z64[..d],
        &[],
        dt as f64,
        &mut zn64[..d],
        &mut scr[..(2 * d)],
    )
    .map_err(|_| IcsoError::InvalidConfig)?;
    for i in 0..d {
        z_next[i] = zn64[i] as f32;
    }
    Ok((op.energy(&z64[..d]), op.energy(&zn64[..d])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_hamiltonian_avf_conserves_energy_and_casimir_1e5_steps() {
        // 3D rigid-body / sheaf cycle with Casimir c = [1, 1, 1]: J is zero-row-sum skew
        let j_mat = [0.0, 1.0, -1.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0];
        let r_mat = [0.0; 9];
        let m_mat = [1.2, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.4];
        let ph = DiscreteGradientPhSheaf {
            dim: 3,
            m_inputs: 0,
            j_mat: &j_mat,
            r_mat: &r_mat,
            b_mat: &[],
            m_mat: &m_mat,
            k4_quartic: 0.15,
        };

        let mut z = [0.8_f64, -0.5, 0.3];
        let z0 = z;
        let h0 = ph.energy(&z0);
        let casimir = [1.0_f64, 1.0, 1.0];
        let mut next = [0.0_f64; 3];
        let mut scratch = [0.0_f64; 6];

        for _ in 0..100_000 {
            ph.step_avf(&z, &[], 0.02, &mut next, &mut scratch).unwrap();
            z = next;
        }

        let h_end = ph.energy(&z);
        let drift = libm::fabs(h_end - h0);
        let cas_err = ph.casimir_residual(&casimir, &z0, &z);
        assert!(drift < 1e-12, "energy drift too large: {drift}");
        assert!(cas_err < 1e-13, "casimir error too large: {cas_err}");
    }
}
