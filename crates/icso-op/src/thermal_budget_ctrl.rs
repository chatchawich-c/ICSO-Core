//! Paper 93: Pontryagin Thermal Shadow-Price Derating & IEEE-754 Tightened Discrete ZOH CBF (`#![no_std]`, Zero-Heap).
//!
//! Provides closed-form `O(1)` Pontryagin shadow-price derating and a Zero-Order-Hold
//! Control Barrier Function (`impl core_ops::SafeProjection`) guaranteeing forward invariance
//! `T_{k+1} <= T_max` under bounded ambient disturbances `delta_amb` and floating-point
//! rounding margin `eps_fp`.

use icso_core::{CoreOpsError, IcsoError, SafeProjection};

/// Closed-form `O(1)` Pontryagin thermal shadow-price derating setpoint:
/// `P* = clamp(P_nom - lambda_shadow * sens_dp, p_min, p_max)`.
#[inline]
pub fn pontryagin_shadow_derate(
    p_nom: f64,
    lambda_shadow: f64,
    thermal_sensitivity: f64,
    p_min: f64,
    p_max: f64,
) -> Result<f64, IcsoError> {
    if !p_nom.is_finite()
        || !lambda_shadow.is_finite()
        || !thermal_sensitivity.is_finite()
        || p_min > p_max
    {
        return Err(IcsoError::InvalidConfig);
    }
    let p_opt = p_nom - lambda_shadow.max(0.0) * thermal_sensitivity.max(0.0);
    Ok(p_opt.clamp(p_min, p_max))
}

/// Discrete ZOH thermal plant & CBF guard:
/// `T_{k+1} = a * T_k + b * u_k + (1 - a) * (T_amb_nom + delta_amb)`.
#[derive(Clone, Copy, Debug)]
pub struct ThermalZohCbfGuard {
    pub temp_curr_k: f64,
    pub temp_max_k: f64,
    pub temp_amb_nom_k: f64,
    pub delta_amb_k: f64,
    pub a_decay: f64,
    pub b_gain: f64,
    pub u_min: f64,
    pub u_max: f64,
}

impl ThermalZohCbfGuard {
    /// Compute the maximum tightened power/actuation `u_safe` guaranteeing `T_{k+1} <= T_max`
    /// for any ambient perturbation `|d| <= delta_amb_k` and IEEE-754 slack `eps_fp >= 0`.
    #[inline]
    pub fn max_safe_control(&self, eps_fp: f64) -> Result<f64, CoreOpsError> {
        if !(self.a_decay > 0.0 && self.a_decay < 1.0)
            || !(self.b_gain > 0.0 && self.b_gain.is_finite())
            || self.delta_amb_k < 0.0
            || eps_fp < 0.0
            || !self.temp_curr_k.is_finite()
            || !self.temp_max_k.is_finite()
            || !self.temp_amb_nom_k.is_finite()
            || self.u_min > self.u_max
        {
            return Err(CoreOpsError::InvalidConfig);
        }
        let worst_amb = self.temp_amb_nom_k + self.delta_amb_k;
        let rhs = self.temp_max_k
            - self.a_decay * self.temp_curr_k
            - (1.0 - self.a_decay) * worst_amb
            - eps_fp;
        let u_safe = rhs / self.b_gain;
        if u_safe < self.u_min {
            return Err(CoreOpsError::InvalidConfig);
        }
        Ok(u_safe.min(self.u_max))
    }

    /// Advance one discrete ZOH thermal step under realized ambient disturbance `d_realized`.
    #[inline]
    pub fn step_plant(&self, u_applied: f64, d_realized: f64) -> f64 {
        self.a_decay * self.temp_curr_k
            + self.b_gain * u_applied
            + (1.0 - self.a_decay) * (self.temp_amb_nom_k + d_realized)
    }

    /// `f32` wrapper returning [`IcsoError::InfeasibleProjection`] when safety projection is infeasible.
    pub fn project_f32(
        &self,
        u_nom: &[f32],
        eps_fp: f32,
        u_out: &mut [f32],
    ) -> Result<(), IcsoError> {
        if u_nom.len() != u_out.len() || u_nom.is_empty() {
            return Err(IcsoError::InvalidDimension);
        }
        let u_safe = self
            .max_safe_control(eps_fp.max(0.0) as f64)
            .map_err(|_| IcsoError::InfeasibleProjection)?;
        for (&un, dst) in u_nom.iter().zip(u_out.iter_mut()) {
            if !un.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
            let clamped = (un as f64).clamp(self.u_min, u_safe);
            *dst = clamped as f32;
        }
        Ok(())
    }
}

impl SafeProjection for ThermalZohCbfGuard {
    fn project_in_place(
        &self,
        u_nom: &[f64],
        eps_fp: f64,
        u_out: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        if u_nom.len() != u_out.len() || u_nom.is_empty() {
            return Err(CoreOpsError::InvalidDimension);
        }
        let u_safe = self.max_safe_control(eps_fp)?;
        for (&un, dst) in u_nom.iter().zip(u_out.iter_mut()) {
            if !un.is_finite() {
                return Err(CoreOpsError::NumericalInstability);
            }
            *dst = un.clamp(self.u_min, u_safe);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p93_pontryagin_and_100k_steps_zero_violations() {
        // Pontryagin O(1) shadow derating
        let p_opt = pontryagin_shadow_derate(1.0, 0.4, 0.5, 0.0, 1.0).unwrap();
        assert!((p_opt - 0.8).abs() < 1e-12);

        // 100,000 steps under SEED = 42 ambient disturbance + IEEE-754 tightening => 0.00% T_max violations
        let mut guard = ThermalZohCbfGuard {
            temp_curr_k: 315.0,
            temp_max_k: 355.0,
            temp_amb_nom_k: 300.0,
            delta_amb_k: 12.0,
            a_decay: 0.92,
            b_gain: 4.5, // at u=1.0 steady state excess = 4.5 / 0.08 = +56.25K -> would exceed 355K!
            u_min: 0.0,
            u_max: 1.0,
        };
        let mut state: u64 = 42;
        let mut violations = 0usize;
        let mut u_out = [0.0_f64; 1];
        for _ in 0..100_000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u01 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            let d_amb = (2.0 * u01 - 1.0) * guard.delta_amb_k;

            // Aggressive nominal command 1.0
            guard.project_in_place(&[1.0], 1e-7, &mut u_out).unwrap();
            let t_next = guard.step_plant(u_out[0], d_amb);
            if t_next > guard.temp_max_k {
                violations += 1;
            }
            guard.temp_curr_k = t_next;
        }
        assert_eq!(
            violations, 0,
            "Expected 0.00% T_max violations over 10^5 steps"
        );
    }
}
