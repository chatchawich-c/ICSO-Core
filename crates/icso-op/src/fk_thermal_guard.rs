//! Paper 106: Semenov–Frank–Kamenetskii Bifurcation Margin & Network Explosion Guard (`#![no_std]`, Zero-Heap).
//!
//! Enforces `delta_FK < 1 / e` (classical Semenov criticality), network spectral coupling `lambda_1(K)`
//! stability check, and forward-invariant dimensionless temperature clamping `theta(t) <= theta_safe < 1`.

use icso_core::IcsoError;

/// Classical Semenov / Frank-Kamenetskii critical threshold `1 / e`.
pub const FK_CRITICAL_SEMENOV: f64 = 1.0 / core::f64::consts::E;

/// Universal gas constant `R` (`J / (mol * K)`).
pub const R_GAS: f64 = 8.314_462_6;

/// Compute dimensionless Frank-Kamenetskii parameter:
/// `delta_FK = (E_a / (R * T_amb^2)) * (L^2 * q_gen / k_th)`.
#[inline]
pub fn frank_kamenetskii_delta(
    q_gen: f64,
    half_len: f64,
    k_th: f64,
    e_act: f64,
    t_amb_k: f64,
) -> Result<f64, IcsoError> {
    if q_gen < 0.0
        || half_len <= 0.0
        || k_th <= 0.0
        || e_act <= 0.0
        || t_amb_k <= 0.0
        || !q_gen.is_finite()
        || !t_amb_k.is_finite()
    {
        return Err(IcsoError::InvalidConfig);
    }
    let scale = e_act / (R_GAS * t_amb_k * t_amb_k);
    Ok(scale * (half_len * half_len * q_gen) / k_th)
}

/// Evaluate network-coupled Frank-Kamenetskii bifurcation margin given local `delta_fk` and
/// coupling matrix spectral radius / dominant eigenvalue `lambda1_k` (`0 <= lambda1_k < 1`).
///
/// Rejects near-explosion regimes (`delta_eff >= 1/e` or `lambda1_k >= 1.0`) with
/// `Err(IcsoError::NonHurwitz)` or `Err(IcsoError::InfeasibleProjection)`.
#[inline]
pub fn certify_fk_network_margin(delta_fk: f64, lambda1_k: f64) -> Result<f64, IcsoError> {
    if !delta_fk.is_finite() || !lambda1_k.is_finite() || delta_fk < 0.0 || lambda1_k < 0.0 {
        return Err(IcsoError::InvalidConfig);
    }
    if lambda1_k >= 1.0 {
        return Err(IcsoError::NonHurwitz);
    }
    let delta_eff = delta_fk / (1.0 - lambda1_k);
    let margin = FK_CRITICAL_SEMENOV - delta_eff;
    if margin <= 1e-6 {
        return Err(IcsoError::InfeasibleProjection);
    }
    Ok(margin)
}

/// Forward-invariant `\Pi_cons` clamp keeping dimensionless Frank-Kamenetskii temperatures
/// `theta[i] <= theta_safe < 1.0` (`theta_safe` strictly sub-critical).
pub fn pi_cons_fk_clamp(theta: &mut [f64], theta_safe: f64) -> Result<usize, IcsoError> {
    if !(0.0 < theta_safe && theta_safe < 1.0) || theta.is_empty() {
        return Err(IcsoError::InvalidConfig);
    }
    let mut clamped = 0usize;
    for v in theta.iter_mut() {
        if !v.is_finite() {
            return Err(IcsoError::NumericalInstability);
        }
        if *v > theta_safe {
            *v = theta_safe;
            clamped += 1;
        } else if *v < 0.0 {
            *v = 0.0;
            clamped += 1;
        }
    }
    Ok(clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p106_fk_explosion_rejection_and_forward_invariance() {
        // Sub-critical local delta_fk with weak network coupling passes
        let d_ok = frank_kamenetskii_delta(8.0, 0.05, 1.2, 48_000.0, 300.0).unwrap();
        assert!(d_ok < FK_CRITICAL_SEMENOV);
        let margin = certify_fk_network_margin(d_ok, 0.15).unwrap();
        assert!(margin > 0.0);

        // Near-explosion / supercritical points are rejected cleanly
        assert_eq!(
            certify_fk_network_margin(FK_CRITICAL_SEMENOV, 0.0),
            Err(IcsoError::InfeasibleProjection)
        );
        assert_eq!(
            certify_fk_network_margin(0.25, 0.40),
            Err(IcsoError::InfeasibleProjection)
        );
        assert_eq!(
            certify_fk_network_margin(0.10, 1.05),
            Err(IcsoError::NonHurwitz)
        );

        // Forward-invariant Pi_cons clamp maintains theta(t) <= theta_safe < 1
        let mut theta = [0.2, 0.95, 1.4, -0.1];
        let theta_safe = 0.85;
        let cnt = pi_cons_fk_clamp(&mut theta, theta_safe).unwrap();
        assert_eq!(cnt, 3);
        for &v in &theta {
            assert!((0.0..=theta_safe).contains(&v));
        }
    }
}
