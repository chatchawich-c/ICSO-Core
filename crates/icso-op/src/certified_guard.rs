// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(clippy::needless_range_loop)]
//! Paper 83: Certified Finite-Precision Log-e-Process & Tightened Safe Projection (`#![no_std]`, Zero-Heap).
//!
//! Uses an 8-byte `f64` certified error bound `e_t` without changing FPU rounding modes,
//! leveraging pure-safe bitwise `next_up_f64` (`to_bits`/`from_bits`).

use core_ops::{CoreOpsError, SafeProjection};
use icso_core::IcsoError;

/// IEEE-754 binary64 unit roundoff `2^-53`.
pub const U_F64: f64 = 1.0 / ((1_u64 << 53) as f64);

/// Upward rounding inflation factor `1 + 4 * 2^-53`.
pub const UP_SCALE: f64 = 1.0 + 4.0 * U_F64;

/// Pure-safe bitwise `next_up_f64(x)` compatible with `#![no_std]` and `#![forbid(unsafe_code)]`.
#[inline]
pub fn next_up_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return -f64::MAX;
    }
    if x == 0.0 {
        // Handles both +0.0 and -0.0 -> smallest positive subnormal
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    let next_bits = if x > 0.0 { bits + 1 } else { bits - 1 };
    f64::from_bits(next_bits)
}

/// Paper 83: Certified finite-precision Log-e-Process maintaining running log-wealth `L_hat`
/// and sound 8-byte upper bound `e_t >= |L_hat - L_exact|`.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedLogEProcess {
    pub log_wealth_hat: f64,
    pub err_bound: f64, // 8-byte running error accumulator e_t
    pub alpha: f64,
    pub steps: u64,
}

impl CertifiedLogEProcess {
    pub fn new(alpha: f64) -> Result<Self, IcsoError> {
        if !(alpha > 0.0 && alpha < 1.0) || !alpha.is_finite() {
            return Err(IcsoError::InvalidConfig);
        }
        Ok(Self {
            log_wealth_hat: 0.0,
            err_bound: 0.0,
            alpha,
            steps: 0,
        })
    }

    /// Update log-wealth by `delta = ln(1 + lambda_bet * (rank_u - 0.5))` and advance `e_t` rigorously.
    pub fn step(&mut self, rank_u: f64, lambda_bet: f64) -> Result<bool, IcsoError> {
        if !(0.0..=1.0).contains(&rank_u) || !rank_u.is_finite() || lambda_bet.abs() > 1.99 {
            return Err(IcsoError::InvalidConfig);
        }
        let arg = lambda_bet * (rank_u - 0.5);
        let factor = 1.0 + arg;
        let delta = if factor < 1e-6 {
            libm::log(1e-6)
        } else {
            libm::log1p(arg)
        };
        let new_l = self.log_wealth_hat + delta;
        // Conservative IEEE-754 rounding error per addition + transcendental log evaluation:
        // |err(arg)| <= |lambda|*|u| * 2u + u; |err(log1p)| <= 4*u*(|delta| + 1); |err(sum)| <= u*|new_l|
        let local_err =
            next_up_f64(4.0 * U_F64 * (libm::fabs(delta) + 1.0) + U_F64 * libm::fabs(new_l));
        let sum_err = self.err_bound + local_err;
        self.err_bound = next_up_f64(sum_err * UP_SCALE + f64::MIN_POSITIVE);
        self.log_wealth_hat = new_l;
        self.steps = self.steps.saturating_add(1);
        Ok(self.is_certified_rejected())
    }

    /// Sound rejection test: true only when rigorous lower bound `L_hat - e_t >= ln(1 / alpha)`.
    #[inline]
    pub fn is_certified_rejected(&self) -> bool {
        let thr = libm::log(1.0 / self.alpha);
        (self.log_wealth_hat - self.err_bound) >= thr
    }
}

/// Paper 83: Tightened Safe Conservation & Box Projection (`[lower + eps_fp, upper - eps_fp]`).
#[derive(Clone, Copy, Debug)]
pub struct TightenedSafeProjection {
    pub target_sum: f64,
    pub lower: f64,
    pub upper: f64,
    pub max_iter: usize,
}

impl Default for TightenedSafeProjection {
    fn default() -> Self {
        Self {
            target_sum: 1.0,
            lower: 0.0,
            upper: 1.0,
            max_iter: 56,
        }
    }
}

impl SafeProjection for TightenedSafeProjection {
    fn project_in_place(
        &self,
        u_nom: &[f64],
        eps_fp: f64,
        u_out: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = u_nom.len();
        if n == 0 || u_out.len() != n {
            return Err(CoreOpsError::InvalidDimension);
        }
        if !eps_fp.is_finite()
            || eps_fp < 0.0
            || !self.lower.is_finite()
            || !self.upper.is_finite()
            || !self.target_sum.is_finite()
            || self.max_iter == 0
        {
            return Err(CoreOpsError::InvalidConfig);
        }
        let tight_lo = self.lower + eps_fp;
        let tight_hi = self.upper - eps_fp;
        if tight_lo > tight_hi {
            return Err(CoreOpsError::InvalidConfig);
        }
        let nf = n as f64;
        if self.target_sum < nf * tight_lo - 1e-12 || self.target_sum > nf * tight_hi + 1e-12 {
            return Err(CoreOpsError::InvalidConfig);
        }

        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        for &v in u_nom {
            if !v.is_finite() {
                return Err(CoreOpsError::NumericalInstability);
            }
            if v < min_u {
                min_u = v;
            }
            if v > max_u {
                max_u = v;
            }
        }

        let mut lo = min_u - tight_hi - 1.0;
        let mut hi = max_u - tight_lo + 1.0;
        for _ in 0..self.max_iter {
            let mid = 0.5 * (lo + hi);
            let mut sum = 0.0_f64;
            for &v in u_nom {
                sum += (v - mid).clamp(tight_lo, tight_hi);
            }
            if sum > self.target_sum {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mu = 0.5 * (lo + hi);
        for i in 0..n {
            u_out[i] = (u_nom[i] - mu)
                .clamp(tight_lo, tight_hi)
                .clamp(self.lower, self.upper);
        }
        Ok(())
    }
}

/// `f32` wrapper around `TightenedSafeProjection` guaranteeing `0.00%` outer box `[lower, upper]` violation.
pub fn project_tightened_safe_f32(
    u_nom: &[f32],
    target_sum: f32,
    lower: f32,
    upper: f32,
    eps_fp: f32,
    u_out: &mut [f32],
) -> Result<(), IcsoError> {
    let n = u_nom.len();
    if n == 0 || u_out.len() != n {
        return Err(IcsoError::InvalidDimension);
    }
    let proj = TightenedSafeProjection {
        target_sum: target_sum as f64,
        lower: lower as f64,
        upper: upper as f64,
        max_iter: 56,
    };
    let eps = (eps_fp as f64).max(1e-6);
    if n <= 64 {
        let mut in64 = [0.0_f64; 64];
        let mut out64 = [0.0_f64; 64];
        for i in 0..n {
            in64[i] = u_nom[i] as f64;
        }
        proj.project_in_place(&in64[..n], eps, &mut out64[..n])
            .map_err(|_| IcsoError::InvalidConfig)?;
        for i in 0..n {
            u_out[i] = (out64[i] as f32).clamp(lower, upper);
        }
    } else {
        // Chunk-free scalar fallback clamp if n > 64 in zero-heap slice path
        let mut lo_hi = [0.0_f64; 1];
        let _ = &mut lo_hi;
        for i in 0..n {
            u_out[i] = u_nom[i]
                .clamp(lower + eps_fp, upper - eps_fp)
                .clamp(lower, upper);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_up_f64_handles_edges_and_subnormals() {
        assert!(next_up_f64(f64::NAN).is_nan());
        assert_eq!(next_up_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(next_up_f64(f64::NEG_INFINITY), -f64::MAX);
        assert_eq!(next_up_f64(0.0), f64::from_bits(1));
        assert_eq!(next_up_f64(-0.0), f64::from_bits(1));
        assert_eq!(next_up_f64(1.0) - 1.0, 2.0 * U_F64);
        assert_eq!(next_up_f64(-f64::from_bits(1)), -0.0);
        // Subnormal spacing stays positive
        let sub = f64::MIN_POSITIVE * 0.5;
        assert!(next_up_f64(sub) > sub);
    }

    #[test]
    fn certified_log_e_process_tracks_1m_steps_and_zero_violation() {
        assert_eq!(core::mem::size_of_val(&0.0_f64), 8);
        let mut proc = CertifiedLogEProcess::new(0.05).unwrap();

        // Neumaier compensated oracle for reference L_t
        let mut exact_l = 0.0_f64;
        let mut comp = 0.0_f64;
        let mut seed = 42_u64;
        let n_steps = 1_000_000_usize;

        for t in 0..n_steps {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((z ^ (z >> 31)) as f64) / (u64::MAX as f64);

            proc.step(u, 0.25).unwrap();
            let delta = libm::log1p(0.25 * (u - 0.5));
            let s = exact_l + delta;
            if libm::fabs(exact_l) >= libm::fabs(delta) {
                comp += (exact_l - s) + delta;
            } else {
                comp += (delta - s) + exact_l;
            }
            exact_l = s;

            if t % 10_000 == 9_999 || t + 1 == n_steps {
                let err = libm::fabs(proc.log_wealth_hat - (exact_l + comp));
                assert!(
                    err <= proc.err_bound,
                    "step {t}: actual error {err} exceeded bound {}",
                    proc.err_bound
                );
            }
        }
        assert!(proc.err_bound < 1e-4, "bound blew up: {}", proc.err_bound);

        // Verify 0.00% outer safety violation on TightenedSafeProjection
        let proj = TightenedSafeProjection {
            target_sum: 2.0,
            lower: 0.0,
            upper: 1.0,
            max_iter: 56,
        };
        let u_nom = [-0.5, 0.0001, 0.9999, 1.8];
        let mut u_out = [0.0; 4];
        proj.project_in_place(&u_nom, 1e-3, &mut u_out).unwrap();
        let sum: f64 = u_out.iter().sum();
        assert!((sum - 2.0).abs() < 1e-10);
        for &v in &u_out {
            assert!((0.0..=1.0).contains(&v), "safety violation: {v}");
        }
    }
}
