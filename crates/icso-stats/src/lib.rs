// SPDX-License-Identifier: MIT OR Apache-2.0
//! `icso-stats`: `#![no_std]` Zero-Heap nonparametric statistics & Q1 Eval Suite.
//!
//! Includes [IMPLEMENTED]:
//! - Rank e-Processes (anytime-valid Ville's inequality)
//! - Chatterjee's rank correlation `\xi_n` and asymptotic normal `T_n`
//! - Fast Theil-Sen robust linear estimator
//! - Weiszfeld Spatial Median
//! - Power-Weighted Anderson-Darling `A^2_PW`
//! - Q1 Evaluation Suite (`Q1EvalReport`)

#![no_std]
#![forbid(unsafe_code)]

use icso_core::IcsoError;

#[inline]
fn median_in_place(vals: &mut [f32]) -> Result<f32, IcsoError> {
    if vals.is_empty() {
        return Err(IcsoError::InvalidDimension);
    }
    for i in 1..vals.len() {
        let key = vals[i];
        if !key.is_finite() {
            return Err(IcsoError::NumericalInstability);
        }
        let mut j = i;
        while j > 0 && vals[j - 1] > key {
            vals[j] = vals[j - 1];
            j -= 1;
        }
        vals[j] = key;
    }
    if !vals[0].is_finite() {
        return Err(IcsoError::NumericalInstability);
    }
    let m = vals.len();
    Ok(if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    })
}

/// Evaluate an anytime-valid Rank e-Process sequence `M_T = prod_t (1 + lambda * (u_t - 0.5))`.
/// Returns `(final_wealth, rejected_at_alpha)`.
pub fn rank_e_process_sequence(
    ranks_u: &[f32],
    lambda_bet: f32,
    alpha: f32,
) -> Result<(f64, bool), IcsoError> {
    if !(alpha > 0.0 && alpha < 1.0 && lambda_bet.abs() <= 1.99) {
        return Err(IcsoError::InvalidConfig);
    }
    let threshold = 1.0 / (alpha as f64);
    let mut wealth = 1.0_f64;
    let mut rejected = false;
    for &u in ranks_u {
        if !(0.0..=1.0).contains(&u) || !u.is_finite() {
            return Err(IcsoError::InvalidConfig);
        }
        let factor = 1.0 + (lambda_bet as f64) * ((u as f64) - 0.5);
        wealth *= if factor < 1e-6 { 1e-6 } else { factor };
        if wealth >= threshold {
            rejected = true;
        }
    }
    Ok((wealth, rejected))
}

/// Compute conformal rank `u_t` of `new_score` among `past_scores` and return single-step e-value.
pub fn sequential_rank_e_value(
    past_scores: &[f32],
    new_score: f32,
    lambda_bet: f32,
) -> Result<f64, IcsoError> {
    if past_scores.is_empty() {
        return Err(IcsoError::InvalidDimension);
    }
    if !new_score.is_finite() || lambda_bet.abs() > 1.99 {
        return Err(IcsoError::InvalidConfig);
    }
    let mut le_count = 1usize;
    for &s in past_scores {
        if !s.is_finite() {
            return Err(IcsoError::NumericalInstability);
        }
        if s <= new_score {
            le_count += 1;
        }
    }
    let u = (le_count as f64) / ((past_scores.len() + 1) as f64);
    let factor = 1.0 + (lambda_bet as f64) * (u - 0.5);
    Ok(if factor < 1e-6 { 1e-6 } else { factor })
}

/// Compute Chatterjee's rank correlation `\xi_n(X, Y)` in `O(n^2)` insertion-sort Zero-Heap
/// (or fast sort) using caller-provided scratch:
/// `scratch_f32.len() >= n` and `scratch_idx.len() >= 2 * n`.
pub fn chatterjee_xi_n(
    x: &[f32],
    y: &[f32],
    scratch_f32: &mut [f32],
    scratch_idx: &mut [usize],
) -> Result<f32, IcsoError> {
    let n = x.len();
    if n < 2 || y.len() != n {
        return Err(IcsoError::InvalidDimension);
    }
    if scratch_f32.len() < n || scratch_idx.len() < 2 * n {
        return Err(IcsoError::BufferTooSmall);
    }
    for i in 0..n {
        if !x[i].is_finite() || !y[i].is_finite() {
            return Err(IcsoError::NumericalInstability);
        }
    }

    let (order_x, order_y) = scratch_idx.split_at_mut(n);
    let order_y = &mut order_y[..n];
    for i in 0..n {
        order_x[i] = i;
        order_y[i] = i;
    }

    // Sort order_x by x[idx]
    for i in 1..n {
        let key = order_x[i];
        let mut j = i;
        while j > 0 && x[order_x[j - 1]] > x[key] {
            order_x[j] = order_x[j - 1];
            j -= 1;
        }
        order_x[j] = key;
    }

    // Sort order_y by y[idx]
    for i in 1..n {
        let key = order_y[i];
        let mut j = i;
        while j > 0 && y[order_y[j - 1]] > y[key] {
            order_y[j] = order_y[j - 1];
            j -= 1;
        }
        order_y[j] = key;
    }

    // Assign mid-ranks r_i in scratch_f32 indexed by original observation index
    let ranks = &mut scratch_f32[..n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && y[order_y[j]] == y[order_y[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f32);
        for k in i..j {
            ranks[order_y[k]] = avg_rank;
        }
        i = j;
    }

    let mut diff_sum = 0.0_f64;
    for k in 0..(n - 1) {
        let r_curr = ranks[order_x[k]] as f64;
        let r_next = ranks[order_x[k + 1]] as f64;
        diff_sum += libm::fabs(r_next - r_curr);
    }

    let nf = n as f64;
    let xi = 1.0 - (3.0 * diff_sum) / (nf * nf - 1.0);
    Ok(xi as f32)
}

/// Compute standardized asymptotic normal Chatterjee statistic `T_n = sqrt(n) * xi_n / sqrt(2/5)`.
pub fn chatterjee_t_n(
    x: &[f32],
    y: &[f32],
    scratch_f32: &mut [f32],
    scratch_idx: &mut [usize],
) -> Result<f32, IcsoError> {
    let xi = chatterjee_xi_n(x, y, scratch_f32, scratch_idx)?;
    let n = x.len() as f64;
    let t_n = libm::sqrt(n) * (xi as f64) / libm::sqrt(0.4);
    Ok(t_n as f32)
}

/// Fast Theil-Sen robust linear regression `(slope, intercept)` without heap allocation.
///
/// `scratch_slopes` must have length `>= n` (stores pairwise slopes up to `scratch_slopes.len()`;
/// if `n*(n-1)/2 <= scratch_slopes.len()` all pairs are used, otherwise deterministic strided pairs).
pub fn fast_theil_sen(
    x: &[f32],
    y: &[f32],
    scratch_slopes: &mut [f32],
) -> Result<(f32, f32), IcsoError> {
    let n = x.len();
    if n < 2 || y.len() != n {
        return Err(IcsoError::InvalidDimension);
    }
    if scratch_slopes.len() < n {
        return Err(IcsoError::BufferTooSmall);
    }

    let total_pairs = n * (n - 1) / 2;
    let cap = scratch_slopes.len();
    let stride = if total_pairs <= cap {
        1
    } else {
        total_pairs.div_ceil(cap)
    };

    let mut count = 0usize;
    let mut pair_idx = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            if pair_idx.is_multiple_of(stride) && count < cap {
                let dx = x[j] - x[i];
                if libm::fabsf(dx) > 1e-12 {
                    scratch_slopes[count] = (y[j] - y[i]) / dx;
                    count += 1;
                }
            }
            pair_idx += 1;
        }
    }
    if count == 0 {
        return Err(IcsoError::SingularMatrix);
    }

    let slope = median_in_place(&mut scratch_slopes[..count])?;
    // Reuse scratch_slopes[..n] for intercepts
    for i in 0..n {
        scratch_slopes[i] = y[i] - slope * x[i];
    }
    let intercept = median_in_place(&mut scratch_slopes[..n])?;
    Ok((slope, intercept))
}

/// Weiszfeld Spatial Median in `d` dimensions (`points_row_major` is `n x d`).
///
/// `out` has length `d`, `scratch` has length `>= d`. Returns iteration count.
pub fn spatial_median(
    points_row_major: &[f32],
    n: usize,
    d: usize,
    out: &mut [f32],
    scratch: &mut [f32],
    max_iter: usize,
    tol: f32,
) -> Result<usize, IcsoError> {
    if n == 0 || d == 0 || points_row_major.len() != n * d || out.len() != d {
        return Err(IcsoError::InvalidDimension);
    }
    if scratch.len() < d {
        return Err(IcsoError::BufferTooSmall);
    }
    if max_iter == 0 || !(tol > 0.0 && tol.is_finite()) {
        return Err(IcsoError::InvalidConfig);
    }

    // Initialize with coordinate-wise mean
    for j in 0..d {
        let mut acc = 0.0_f64;
        for i in 0..n {
            let v = points_row_major[i * d + j];
            if !v.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
            acc += v as f64;
        }
        out[j] = (acc / (n as f64)) as f32;
    }

    let next = &mut scratch[..d];
    for iter in 1..=max_iter {
        for item in next.iter_mut() {
            *item = 0.0;
        }
        let mut w_sum = 0.0_f64;

        for i in 0..n {
            let row = &points_row_major[i * d..(i + 1) * d];
            let mut dist2 = 0.0_f64;
            for j in 0..d {
                let diff = (row[j] - out[j]) as f64;
                dist2 += diff * diff;
            }
            let dist = libm::sqrt(dist2).max(1e-12);
            let w = 1.0 / dist;
            w_sum += w;
            for j in 0..d {
                next[j] += (w * (row[j] as f64)) as f32;
            }
        }

        let mut step_norm2 = 0.0_f64;
        for j in 0..d {
            let updated = (next[j] as f64 / w_sum) as f32;
            let diff = (updated - out[j]) as f64;
            step_norm2 += diff * diff;
            out[j] = updated;
        }
        if libm::sqrt(step_norm2) < tol as f64 {
            return Ok(iter);
        }
    }

    Ok(max_iter)
}

/// Power-Weighted Anderson-Darling statistic `A^2_PW` on sorted uniform PIT values `u in (0, 1)`.
pub fn anderson_darling_pw(sorted_u: &[f32], weight_power: f32) -> Result<f32, IcsoError> {
    let n = sorted_u.len();
    if n == 0 {
        return Err(IcsoError::InvalidDimension);
    }
    if !(weight_power >= 0.0 && weight_power.is_finite()) {
        return Err(IcsoError::InvalidConfig);
    }
    let nf = n as f64;
    let mut sum = 0.0_f64;
    for i in 0..n {
        let u_i = (sorted_u[i] as f64).clamp(1e-7, 1.0 - 1e-7);
        let u_rev = (sorted_u[n - 1 - i] as f64).clamp(1e-7, 1.0 - 1e-7);
        if i > 0 && sorted_u[i] < sorted_u[i - 1] {
            return Err(IcsoError::InvalidConfig);
        }
        let coeff = (2 * i + 1) as f64;
        let w_tail = libm::pow(
            1.0 / (u_i * (1.0 - u_i)).max(1e-7),
            (weight_power as f64) * 0.25,
        );
        sum += coeff * w_tail * (libm::log(u_i) + libm::log(1.0 - u_rev));
    }
    let stat = -nf - sum / nf;
    Ok(if stat < 0.0 { 0.0 } else { stat as f32 })
}

/// Q1 Evaluation Suite summary report [IMPLEMENTED].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q1EvalReport {
    pub xi_n: f32,
    pub t_n: f32,
    pub e_wealth: f64,
    pub e_rejected: bool,
    pub theil_sen_slope: f32,
    pub theil_sen_intercept: f32,
    pub ad_pw: f32,
}

/// Run Q1 evaluation suite on paired `(x, y)` and sorted PIT `sorted_u`.
/// `scratch_f32` >= `max(n, pairs)` and `scratch_idx` >= `2 * n`.
pub fn run_q1_eval_suite(
    x: &[f32],
    y: &[f32],
    sorted_u: &[f32],
    alpha: f32,
    scratch_f32: &mut [f32],
    scratch_idx: &mut [usize],
) -> Result<Q1EvalReport, IcsoError> {
    let xi_n = chatterjee_xi_n(x, y, scratch_f32, scratch_idx)?;
    let t_n = chatterjee_t_n(x, y, scratch_f32, scratch_idx)?;
    let (theil_sen_slope, theil_sen_intercept) = fast_theil_sen(x, y, scratch_f32)?;
    let (e_wealth, e_rejected) = rank_e_process_sequence(sorted_u, 0.75, alpha)?;
    let ad_pw = anderson_darling_pw(sorted_u, 1.0)?;

    Ok(Q1EvalReport {
        xi_n,
        t_n,
        e_wealth,
        e_rejected,
        theil_sen_slope,
        theil_sen_intercept,
        ad_pw,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use icso_core::{DeterministicRng, DEFAULT_SEED};

    #[test]
    fn chatterjee_xi_detects_noiseless_nonlinear_and_independence() {
        let n = 64;
        let mut x = [0.0_f32; 64];
        let mut y_sin = [0.0_f32; 64];
        let mut y_indep = [0.0_f32; 64];
        let mut rng = DeterministicRng::new(DEFAULT_SEED);
        for i in 0..n {
            let xi =
                -core::f32::consts::PI + core::f32::consts::TAU * (i as f32) / ((n - 1) as f32);
            x[i] = xi;
            y_sin[i] = libm::sinf(xi);
            y_indep[i] = rng.next_f32();
        }
        let mut sf = [0.0_f32; 64];
        let mut si = [0usize; 128];
        let xi_dep = chatterjee_xi_n(&x, &y_sin, &mut sf, &mut si).unwrap();
        let xi_ind = chatterjee_xi_n(&x, &y_indep, &mut sf, &mut si).unwrap();
        assert!(xi_dep > 0.85, "expected xi_dep > 0.85, got {xi_dep}");
        assert!(
            xi_ind.abs() < 0.25,
            "expected |xi_ind| < 0.25, got {xi_ind}"
        );
    }

    #[test]
    fn ville_inequality_rank_e_process_under_null() {
        let mut rng = DeterministicRng::new(DEFAULT_SEED);
        let alpha = 0.05_f32;
        let trials = 200;
        let mut false_alarms = 0;
        for _ in 0..trials {
            let mut u = [0.0_f32; 50];
            for item in u.iter_mut() {
                *item = rng.next_f32();
            }
            let (_, rejected) = rank_e_process_sequence(&u, 0.5, alpha).unwrap();
            if rejected {
                false_alarms += 1;
            }
        }
        assert!((false_alarms as f32) / (trials as f32) <= alpha + 0.02);
    }

    #[test]
    fn theil_sen_resists_30_percent_outliers() {
        let x = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let mut y = [3.0_f32, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0];
        // Corrupt 3/10 points with huge outliers
        y[1] = 500.0;
        y[5] = -300.0;
        y[8] = 999.0;
        let mut scratch = [0.0_f32; 64];
        let (slope, intercept) = fast_theil_sen(&x, &y, &mut scratch).unwrap();
        assert!((slope - 2.0).abs() < 0.25, "slope={slope}");
        assert!((intercept - 1.0).abs() < 1.0, "intercept={intercept}");
    }

    #[test]
    fn spatial_median_symmetric_cross_is_origin() {
        let pts = [1.0_f32, 0.0, -1.0, 0.0, 0.0, 2.0, 0.0, -2.0];
        let mut out = [0.0_f32; 2];
        let mut scratch = [0.0_f32; 2];
        let iters = spatial_median(&pts, 4, 2, &mut out, &mut scratch, 64, 1e-6).unwrap();
        assert!(iters > 0);
        assert!(out[0].abs() < 1e-4 && out[1].abs() < 1e-4);
    }

    #[test]
    fn anderson_darling_pw_nonnegative_and_sensitive() {
        let uniform = [0.1_f32, 0.3, 0.5, 0.7, 0.9];
        let skewed = [0.01_f32, 0.02, 0.05, 0.1, 0.2];
        let ad_u = anderson_darling_pw(&uniform, 1.0).unwrap();
        let ad_s = anderson_darling_pw(&skewed, 1.0).unwrap();
        assert!(ad_u >= 0.0);
        assert!(ad_s > ad_u);
    }
}
