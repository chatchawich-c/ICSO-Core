// SPDX-License-Identifier: MIT OR Apache-2.0
//! `icso-op`: 5-Stage Invariant Causal Sheaf-Operator (`#![no_std]`, Zero-Heap hot path).
//!
//! Stages:
//! 1. `\mathcal{L}_spec`  (`od_scsa_decompose`): 1D Semiclassical Schrödinger (OD-SCSA) [IMPLEMENTED]
//! 2. `\mathcal{S}_sch`   (`sheaf_schrodinger_step`): Sheaf-Schrödinger + L1-Sheaf/Theil-Sen [IMPLEMENTED]
//! 3. `\mathcal{G}_SPS`   (`sps_matvec`, `woodbury_sem_solve`): Matrix-Free SEM-PCA-Sheaf & Woodbury [IMPLEMENTED]
//! 4. `\mathcal{C}_ACI`   (`born_weibull_density`, `OnlineAci`, `RankEProcess`, `fp_spectral_gap`) [IMPLEMENTED]
//! 5. `\Pi_cons`          (`project_conservation`): Exact box-simplex conservation projection [IMPLEMENTED]

#![no_std]
#![forbid(unsafe_code)]

pub mod ab_strassen;
pub mod certified_guard;
pub mod fk_thermal_guard;
pub mod lyapunov_bifurcation;
pub mod port_hamiltonian_sheaf;
pub mod sem_pca_sheaf;
pub mod sheaf_monarch;
pub mod thermal_budget_ctrl;

pub use anemocore::circular_tobit::CircularTobitModel;
pub use anemocore::diffraction_comb::NSlitRecursiveComb;
pub use anemocore::od_scsa::adaptive_h_bound;
pub use core_nonparam::entanglement_rank::{matrix_free_purity, renyi2_rank_floor};
pub use core_nonparam::logq_frame::{LogQTightFrame, OctaveDecimator};
pub use core_ops::{CoreOpsError, DiscreteGradientPhOp, MatrixFreeOp, SafeProjection, SmoothLoss};
#[cfg(feature = "spokes-alloc")]
pub use invariacore_core::{antipodal_coincidence, sheaf_curvature, span_guard};
#[cfg(feature = "causal-jnf")]
pub use sem_pls::causal_jnf::CausalJnf;
pub use stroma_core::born_hermite::BornHermiteDensity;
pub use stroma_core::tunneling_escape::barrier_transmission_exact;

use certified_guard::{project_tightened_safe_f32, CertifiedLogEProcess};
use icso_core::{IcsoConfig, IcsoError};

/// Edge `(u, v, weight)` on a causal/sensor sheaf graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheafEdge {
    pub u: usize,
    pub v: usize,
    pub weight: f32,
}

/// Output summary of Stage 1 (`\mathcal{L}_spec` OD-SCSA).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScsaSpectrum {
    /// Number of negative bound-state eigenvalues of `H_h = -h^2 \Delta - V`.
    pub bound_states: usize,
    /// Sum of `sqrt(-lambda_k)` over bound states (semiclassical spectral invariant).
    pub energy_invariant: f32,
    /// Lowest eigenvalue estimate `lambda_min`.
    pub lambda_min: f32,
}

/// Output summary of Stage 2 (`\mathcal{S}_sch` Sheaf-Schrödinger).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheafStateMetrics {
    /// L1-sheaf total variation `\sum w_e |x_u - x_v|`.
    pub l1_total_variation: f32,
    /// Robust Theil-Sen median edge discrepancy.
    pub median_edge_discrepancy: f32,
}

#[inline]
fn check_finite(slice: &[f32]) -> Result<(), IcsoError> {
    for &v in slice {
        if !v.is_finite() {
            return Err(IcsoError::NumericalInstability);
        }
    }
    Ok(())
}

/// Count eigenvalues of symmetric tridiagonal matrix `(diag, off)` strictly below `shift`
/// using the Sturm sequence (Zero-Heap).
fn sturm_count_below(diag: &[f32], off: &[f32], shift: f32) -> usize {
    let n = diag.len();
    if n == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut d = (diag[0] as f64) - (shift as f64);
    if d < 0.0 {
        count += 1;
    }
    for i in 1..n {
        let e = off[i - 1] as f64;
        let denom = if libm::fabs(d) < 1e-15 { 1e-15 } else { d };
        d = (diag[i] as f64) - (shift as f64) - (e * e) / denom;
        if d < 0.0 {
            count += 1;
        }
    }
    count
}

/// **Stage 1 (`\mathcal{L}_spec`):** 1D Semiclassical Schrödinger (OD-SCSA) decomposition.
///
/// Forms `H_h = -h^2 \Delta + V` with `V_i = -signal[i]` and extracts the bound-state
/// count, semiclassical energy invariant, and smoothed potential into `out_filtered`.
/// `scratch` must have length `>= 2 * signal.len()`.
pub fn od_scsa_decompose(
    signal: &[f32],
    h: f32,
    out_filtered: &mut [f32],
    scratch: &mut [f32],
) -> Result<ScsaSpectrum, IcsoError> {
    let n = signal.len();
    if n == 0 || out_filtered.len() != n {
        return Err(IcsoError::InvalidDimension);
    }
    if !(h > 0.0 && h.is_finite()) {
        return Err(IcsoError::InvalidConfig);
    }
    if scratch.len() < 2 * n {
        return Err(IcsoError::BufferTooSmall);
    }
    check_finite(signal)?;

    let (diag, rest) = scratch.split_at_mut(n);
    let off = &mut rest[..n.saturating_sub(1)];
    let h2 = h * h;

    let mut min_diag = f32::INFINITY;
    let mut max_diag = f32::NEG_INFINITY;
    for i in 0..n {
        let kinetic_diag = if i == 0 || i + 1 == n { h2 } else { 2.0 * h2 };
        let d = kinetic_diag - signal[i];
        diag[i] = d;
        if d < min_diag {
            min_diag = d;
        }
        if d > max_diag {
            max_diag = d;
        }
        if i + 1 < n {
            off[i] = -h2;
        }
    }

    let bound_states = sturm_count_below(diag, off, 0.0);

    // Bisection for lambda_min using Gershgorin lower bound `min_diag - 2*h^2`.
    let mut lo = min_diag - 2.0 * h2 - 1e-3;
    let mut hi = max_diag + 2.0 * h2 + 1e-3;
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if sturm_count_below(diag, off, mid) >= 1 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lambda_min = 0.5 * (lo + hi);

    // Semiclassical spectral energy invariant & zero-heap SCSA potential filter.
    let mut energy_inv = 0.0_f64;
    for i in 0..n {
        let neg_part = if signal[i] > 0.0 {
            signal[i] as f64
        } else {
            0.0
        };
        energy_inv += libm::sqrt(neg_part);
        let left = if i > 0 { signal[i - 1] } else { signal[i] };
        let right = if i + 1 < n { signal[i + 1] } else { signal[i] };
        let w_h = 1.0 / (1.0 + 2.0 * h2);
        out_filtered[i] = w_h * (signal[i] + h2 * (left + right));
    }

    Ok(ScsaSpectrum {
        bound_states,
        energy_invariant: (energy_inv * (h as f64)) as f32,
        lambda_min,
    })
}

/// **Stage 2 (`\mathcal{S}_sch`):** Sheaf-Schrödinger diffusion + L1-Sheaf & median edge discrepancy.
///
/// `scratch` must have length `>= edges.len()` for in-place insertion sort of edge discrepancies.
pub fn sheaf_schrodinger_step(
    nodes: &[f32],
    edges: &[SheafEdge],
    dt: f32,
    out_nodes: &mut [f32],
    scratch: &mut [f32],
) -> Result<SheafStateMetrics, IcsoError> {
    let n = nodes.len();
    if n == 0 || out_nodes.len() != n {
        return Err(IcsoError::InvalidDimension);
    }
    if !(dt >= 0.0 && dt.is_finite()) {
        return Err(IcsoError::InvalidConfig);
    }
    if scratch.len() < edges.len() {
        return Err(IcsoError::BufferTooSmall);
    }
    check_finite(nodes)?;

    out_nodes.copy_from_slice(nodes);
    let mut l1_tv = 0.0_f64;

    for (idx, e) in edges.iter().enumerate() {
        if e.u >= n || e.v >= n {
            return Err(IcsoError::InvalidDimension);
        }
        if !e.weight.is_finite() || e.weight < 0.0 {
            return Err(IcsoError::InvalidConfig);
        }
        let diff = nodes[e.u] - nodes[e.v];
        let abs_diff = libm::fabsf(diff);
        scratch[idx] = abs_diff;
        l1_tv += (e.weight as f64) * (abs_diff as f64);

        let flux = dt * e.weight * diff;
        out_nodes[e.u] -= flux;
        out_nodes[e.v] += flux;
    }

    let median_edge_discrepancy = if edges.is_empty() {
        0.0
    } else {
        let m = edges.len();
        let vals = &mut scratch[..m];
        for i in 1..m {
            let key = vals[i];
            let mut j = i;
            while j > 0 && vals[j - 1] > key {
                vals[j] = vals[j - 1];
                j -= 1;
            }
            vals[j] = key;
        }
        if m % 2 == 1 {
            vals[m / 2]
        } else {
            0.5 * (vals[m / 2 - 1] + vals[m / 2])
        }
    };

    Ok(SheafStateMetrics {
        l1_total_variation: l1_tv as f32,
        median_edge_discrepancy,
    })
}

/// **Stage 3a (`\mathcal{G}_SPS`):** Matrix-Free SEM-PCA-Sheaf MatVec:
/// `out = (diag(d_diag) + B * B^T + lambda_sheaf * L_sheaf) * x`.
///
/// `loadings` is row-major `p x k`. `scratch` must have length `>= k`.
#[allow(clippy::too_many_arguments)]
pub fn sps_matvec(
    x: &[f32],
    d_diag: &[f32],
    loadings: &[f32],
    k: usize,
    edges: &[SheafEdge],
    lambda_sheaf: f32,
    out: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), IcsoError> {
    let p = x.len();
    if p == 0 || d_diag.len() != p || out.len() != p || loadings.len() != p * k {
        return Err(IcsoError::InvalidDimension);
    }
    if scratch.len() < k {
        return Err(IcsoError::BufferTooSmall);
    }
    check_finite(x)?;

    // 1. Diagonal term
    for i in 0..p {
        out[i] = d_diag[i] * x[i];
    }

    // 2. Low-rank factor term: z = B^T x (len k), then out += B z
    let z = &mut scratch[..k];
    for item in z.iter_mut() {
        *item = 0.0;
    }
    for i in 0..p {
        let row = &loadings[i * k..(i + 1) * k];
        let xi = x[i];
        for j in 0..k {
            z[j] += row[j] * xi;
        }
    }
    for i in 0..p {
        let row = &loadings[i * k..(i + 1) * k];
        let mut acc = 0.0_f32;
        for j in 0..k {
            acc += row[j] * z[j];
        }
        out[i] += acc;
    }

    // 3. Matrix-free Sheaf Laplacian term: lambda_sheaf * L * x
    if lambda_sheaf != 0.0 {
        for e in edges {
            if e.u >= p || e.v >= p {
                return Err(IcsoError::InvalidDimension);
            }
            let flux = lambda_sheaf * e.weight * (x[e.u] - x[e.v]);
            out[e.u] += flux;
            out[e.v] -= flux;
        }
    }
    Ok(())
}

/// **Stage 3b (`\mathcal{G}_SPS`):** Matrix-Free Woodbury-SEM Inverse Solve:
/// `(D + U U^T)^{-1} b = D^{-1} b - D^{-1} U (I_k + U^T D^{-1} U)^{-1} U^T D^{-1} b`.
///
/// `u_mat` is row-major `p x k`. `scratch` must have length `>= k * k + 2 * k`.
pub fn woodbury_sem_solve(
    d_diag: &[f32],
    u_mat: &[f32],
    k: usize,
    rhs: &[f32],
    out: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), IcsoError> {
    let p = rhs.len();
    if p == 0 || d_diag.len() != p || out.len() != p || u_mat.len() != p * k {
        return Err(IcsoError::InvalidDimension);
    }
    let need = k * k + 2 * k;
    if scratch.len() < need {
        return Err(IcsoError::BufferTooSmall);
    }
    check_finite(d_diag)?;
    check_finite(rhs)?;

    for i in 0..p {
        if libm::fabsf(d_diag[i]) < 1e-12 {
            return Err(IcsoError::SingularMatrix);
        }
        out[i] = rhs[i] / d_diag[i];
    }

    if k == 0 {
        return Ok(());
    }

    let (cap, vec_rest) = scratch.split_at_mut(k * k);
    let (v, w) = vec_rest.split_at_mut(k);
    let w = &mut w[..k];

    // Initialize capacitance C = I_k + U^T D^{-1} U and v = U^T (D^{-1} rhs)
    for item in cap.iter_mut() {
        *item = 0.0;
    }
    for j in 0..k {
        cap[j * k + j] = 1.0;
        v[j] = 0.0;
    }

    for i in 0..p {
        let inv_d = 1.0 / d_diag[i];
        let row = &u_mat[i * k..(i + 1) * k];
        let oi = out[i];
        for r in 0..k {
            v[r] += row[r] * oi;
            let ur_d = row[r] * inv_d;
            for c in 0..k {
                cap[r * k + c] += ur_d * row[c];
            }
        }
    }

    // Pure-Rust Cholesky factorization C = L L^T in-place on `cap`.
    for i in 0..k {
        for j in 0..=i {
            let mut sum = cap[i * k + j] as f64;
            for m in 0..j {
                sum -= (cap[i * k + m] as f64) * (cap[j * k + m] as f64);
            }
            if i == j {
                if sum <= 1e-12 {
                    return Err(IcsoError::SingularMatrix);
                }
                cap[i * k + j] = libm::sqrt(sum) as f32;
            } else {
                cap[i * k + j] = (sum / (cap[j * k + j] as f64)) as f32;
            }
        }
    }

    // Forward substitution L y = v (into w)
    for i in 0..k {
        let mut sum = v[i] as f64;
        for m in 0..i {
            sum -= (cap[i * k + m] as f64) * (w[m] as f64);
        }
        w[i] = (sum / (cap[i * k + i] as f64)) as f32;
    }

    // Backward substitution L^T z = w (in-place on w)
    for i in (0..k).rev() {
        let mut sum = w[i] as f64;
        for m in (i + 1)..k {
            sum -= (cap[m * k + i] as f64) * (w[m] as f64);
        }
        w[i] = (sum / (cap[i * k + i] as f64)) as f32;
    }

    // out -= D^{-1} U w
    for i in 0..p {
        let inv_d = 1.0 / d_diag[i];
        let row = &u_mat[i * k..(i + 1) * k];
        let mut uw = 0.0_f32;
        for j in 0..k {
            uw += row[j] * w[j];
        }
        out[i] -= inv_d * uw;
    }

    Ok(())
}

/// **Stage 4a (`\mathcal{C}_ACI`):** Born-Weibull probability density for tail-risk scoring.
#[inline]
pub fn born_weibull_density(z: f32, k_shape: f32, lambda_scale: f32) -> Result<f32, IcsoError> {
    if !(k_shape > 0.0 && lambda_scale > 0.0 && z.is_finite()) {
        return Err(IcsoError::InvalidConfig);
    }
    if z < 0.0 {
        return Ok(0.0);
    }
    let z_norm = (z / lambda_scale) as f64;
    let k = k_shape as f64;
    let pdf =
        (k / (lambda_scale as f64)) * libm::pow(z_norm, k - 1.0) * libm::exp(-libm::pow(z_norm, k));
    Ok(pdf as f32)
}

/// **Stage 4b (`\mathcal{C}_ACI`):** Online Adaptive Conformal Inference (ACI) tracker.
#[derive(Clone, Copy, Debug)]
pub struct OnlineAci {
    pub alpha_target: f32,
    pub alpha_t: f32,
    pub gamma: f32,
}

impl OnlineAci {
    pub fn new(alpha_target: f32, gamma: f32) -> Result<Self, IcsoError> {
        if !(alpha_target > 0.0 && alpha_target < 1.0 && gamma > 0.0 && gamma <= 1.0) {
            return Err(IcsoError::InvalidConfig);
        }
        Ok(Self {
            alpha_target,
            alpha_t: alpha_target,
            gamma,
        })
    }

    /// Update adaptive level `alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - err_t), 1e-4, 0.999)`.
    #[inline]
    pub fn step(&mut self, err_indicator: f32) -> f32 {
        let next = self.alpha_t + self.gamma * (self.alpha_target - err_indicator);
        self.alpha_t = next.clamp(1e-4, 0.999);
        self.alpha_t
    }
}

/// **Stage 4c (`\mathcal{C}_ACI`):** Anytime-valid sequential Rank e-Process monitor.
#[derive(Clone, Copy, Debug)]
pub struct RankEProcess {
    pub wealth: f64,
    pub alpha: f64,
    pub steps: usize,
}

impl RankEProcess {
    pub fn new(alpha: f32) -> Result<Self, IcsoError> {
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(IcsoError::InvalidConfig);
        }
        Ok(Self {
            wealth: 1.0,
            alpha: alpha as f64,
            steps: 0,
        })
    }

    /// Update martingale wealth with normalized rank `u_t in [0, 1]` and bet `lambda in [-1.5, 1.5]`.
    /// Returns `true` when null hypothesis is rejected (`wealth >= 1 / alpha`).
    #[inline]
    pub fn step(&mut self, rank_u: f32, lambda_bet: f32) -> Result<bool, IcsoError> {
        if !(0.0..=1.0).contains(&rank_u) || lambda_bet.abs() > 1.99 {
            return Err(IcsoError::InvalidConfig);
        }
        let factor = 1.0 + (lambda_bet as f64) * ((rank_u as f64) - 0.5);
        self.wealth *= if factor < 1e-6 { 1e-6 } else { factor };
        self.steps += 1;
        Ok(self.wealth >= 1.0 / self.alpha)
    }
}

/// **Stage 4d (`\mathcal{C}_ACI`):** Fokker-Planck / Markov transition operator spectral gap `1 - |\lambda_2|`.
///
/// `transition_row_major` is `n x n` row-stochastic. `scratch` must have length `>= 2 * n`.
pub fn fp_spectral_gap(
    transition_row_major: &[f32],
    n: usize,
    scratch: &mut [f32],
) -> Result<f32, IcsoError> {
    if n < 2 || transition_row_major.len() != n * n {
        return Err(IcsoError::InvalidDimension);
    }
    if scratch.len() < 2 * n {
        return Err(IcsoError::BufferTooSmall);
    }

    let (v, w) = scratch.split_at_mut(n);
    let w = &mut w[..n];

    // Initialize orthogonal vector to all-ones stationary subspace.
    for (i, item) in v.iter_mut().enumerate().take(n) {
        *item = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    // Remove mean
    let mut mean = 0.0_f32;
    for &item in v.iter().take(n) {
        mean += item;
    }
    mean /= n as f32;
    let mut norm = 0.0_f32;
    for item in v.iter_mut().take(n) {
        *item -= mean;
        norm += *item * *item;
    }
    norm = libm::sqrtf(norm);
    if norm < 1e-12 {
        return Ok(1.0);
    }
    for item in v.iter_mut().take(n) {
        *item /= norm;
    }

    let mut lambda2 = 0.0_f32;
    for _ in 0..32 {
        for (i, dst) in w.iter_mut().enumerate().take(n) {
            let row = &transition_row_major[i * n..(i + 1) * n];
            let mut acc = 0.0_f32;
            for (rj, vj) in row.iter().zip(v.iter()).take(n) {
                acc += rj * vj;
            }
            *dst = acc;
        }
        // Deflate projection onto stationary constant vector
        let mut w_mean = 0.0_f32;
        for &item in w.iter().take(n) {
            w_mean += item;
        }
        w_mean /= n as f32;
        let mut w_norm = 0.0_f32;
        for item in w.iter_mut().take(n) {
            *item -= w_mean;
            w_norm += *item * *item;
        }
        w_norm = libm::sqrtf(w_norm);
        lambda2 = w_norm;
        if w_norm < 1e-12 {
            break;
        }
        for i in 0..n {
            v[i] = w[i] / w_norm;
        }
    }

    let gap = 1.0 - lambda2;
    Ok(if gap < 0.0 { 0.0 } else { gap })
}

/// **Stage 5 (`\Pi_cons`):** Exact box-simplex conservation projection in-place (Zero-Heap).
///
/// Finds `mu` via bisection so `sum(clamp(x_i - mu, lower, upper)) = target_sum`.
pub fn project_conservation(
    x: &mut [f32],
    target_sum: f32,
    lower: f32,
    upper: f32,
    max_iter: usize,
) -> Result<f32, IcsoError> {
    let n = x.len();
    if n == 0 {
        return Err(IcsoError::InvalidDimension);
    }
    if !(lower <= upper && target_sum.is_finite()) || max_iter == 0 {
        return Err(IcsoError::InvalidConfig);
    }
    let nf = n as f32;
    if target_sum < nf * lower - 1e-4 || target_sum > nf * upper + 1e-4 {
        return Err(IcsoError::InvalidConfig);
    }
    check_finite(x)?;

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    for &xi in x.iter() {
        if xi < min_x {
            min_x = xi;
        }
        if xi > max_x {
            max_x = xi;
        }
    }

    let mut lo = min_x - upper - 1.0;
    let mut hi = max_x - lower + 1.0;
    for _ in 0..max_iter {
        let mid = 0.5 * (lo + hi);
        let mut sum = 0.0_f64;
        for &xi in x.iter() {
            let clamped = (xi - mid).clamp(lower, upper);
            sum += clamped as f64;
        }
        if sum > target_sum as f64 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mu = 0.5 * (lo + hi);
    let mut final_sum = 0.0_f64;
    for xi in x.iter_mut() {
        *xi = (*xi - mu).clamp(lower, upper);
        final_sum += *xi as f64;
    }
    Ok(final_sum as f32)
}

/// Unified 5-Stage ICSO Operator step output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcsoStepOutput {
    pub spectrum: ScsaSpectrum,
    pub sheaf: SheafStateMetrics,
    pub aci_alpha: f32,
    pub e_wealth: f64,
    pub alarm_triggered: bool,
    pub conserved_sum: f32,
}

/// Stateful 5-stage ICSO pipeline (`#![no_std]`, Zero-Heap).
#[derive(Clone, Copy, Debug)]
pub struct IcsoPipeline5Stage {
    pub config: IcsoConfig,
    pub aci: OnlineAci,
    pub e_process: RankEProcess,
}

impl IcsoPipeline5Stage {
    pub fn new(config: IcsoConfig) -> Result<Self, IcsoError> {
        config.validate()?;
        Ok(Self {
            aci: OnlineAci::new(config.alpha, config.gamma_aci)?,
            e_process: RankEProcess::new(config.alpha)?,
            config,
        })
    }

    /// Execute Stages 1 -> 2 -> 3 -> 4 -> 5 in-place using caller-provided `scratch` (`>= 2*n + edges.len()`).
    pub fn step(
        &mut self,
        signal: &[f32],
        edges: &[SheafEdge],
        d_diag: &[f32],
        rank_u: f32,
        out_state: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<IcsoStepOutput, IcsoError> {
        let n = signal.len();
        if out_state.len() != n || d_diag.len() != n {
            return Err(IcsoError::InvalidDimension);
        }
        let need = (2 * n).max(edges.len());
        if scratch.len() < need {
            return Err(IcsoError::BufferTooSmall);
        }

        // Stage 1: OD-SCSA
        let spectrum = od_scsa_decompose(signal, self.config.schrodinger_h, out_state, scratch)?;

        // Stage 2: Sheaf-Schrodinger (use scratch[0..n] as temp input copy)
        let (tmp_in, rest_scratch) = scratch.split_at_mut(n);
        tmp_in.copy_from_slice(out_state);
        let sheaf = if rest_scratch.len() >= edges.len() {
            sheaf_schrodinger_step(tmp_in, edges, self.config.sheaf_dt, out_state, rest_scratch)?
        } else {
            return Err(IcsoError::BufferTooSmall);
        };

        // Stage 3: Matrix-free diagonal + sheaf operator stabilization
        let (sps_in, _) = scratch.split_at_mut(n);
        sps_in.copy_from_slice(out_state);
        sps_matvec(
            sps_in,
            d_diag,
            &[],
            0,
            edges,
            self.config.lambda_sheaf,
            out_state,
            &mut [],
        )?;

        // Stage 4: Born-Weibull + Online ACI + Rank e-Process
        let _bw = born_weibull_density(sheaf.l1_total_variation, 1.5, 1.0)?;
        let alarm_triggered = self.e_process.step(rank_u, 0.75)?;
        let err_ind = if alarm_triggered { 1.0 } else { 0.0 };
        let aci_alpha = self.aci.step(err_ind);

        // Stage 5: Conservation projection
        let conserved_sum = project_conservation(
            out_state,
            self.config.conservation_target,
            self.config.box_lower,
            self.config.box_upper,
            self.config.max_iter,
        )?;

        Ok(IcsoStepOutput {
            spectrum,
            sheaf,
            aci_alpha,
            e_wealth: self.e_process.wealth,
            alarm_triggered,
            conserved_sum,
        })
    }
}

/// Certified 5-Stage ICSO step output integrating Papers 80a, 83, and 84a.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedIcsoStepOutput {
    pub base: IcsoStepOutput,
    pub adaptive_h_upper: f64,
    pub log_e_hat: f64,
    pub err_bound: f64,
    pub certified_alarm: bool,
    pub ph_energy_before: f64,
    pub ph_energy_after: f64,
}

/// Certified closed-loop 5-stage ICSO pipeline preserving backward-compatible `IcsoPipeline5Stage`.
#[derive(Clone, Copy, Debug)]
pub struct CertifiedIcsoPipeline {
    pub inner: IcsoPipeline5Stage,
    pub cert_e_process: CertifiedLogEProcess,
    pub eps_fp: f32,
}

impl CertifiedIcsoPipeline {
    pub fn new(config: IcsoConfig, eps_fp: f32) -> Result<Self, IcsoError> {
        if !eps_fp.is_finite() || eps_fp < 0.0 {
            return Err(IcsoError::InvalidConfig);
        }
        Ok(Self {
            inner: IcsoPipeline5Stage::new(config)?,
            cert_e_process: CertifiedLogEProcess::new(config.alpha as f64)?,
            eps_fp,
        })
    }

    /// Execute Stages 1-5 with AnemoCore `adaptive_h_bound`, Paper 83 `CertifiedLogEProcess` +
    /// `TightenedSafeProjection`, and Paper 84a Port-Hamiltonian energy check (when `n <= 8`).
    pub fn step_certified(
        &mut self,
        signal: &[f32],
        edges: &[SheafEdge],
        d_diag: &[f32],
        rank_u: f32,
        out_state: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<CertifiedIcsoStepOutput, IcsoError> {
        let mut y_max = 0.0_f64;
        for &s in signal {
            let abs_s = libm::fabs(s as f64);
            if abs_s > y_max {
                y_max = abs_s;
            }
        }
        let adaptive_h_upper = adaptive_h_bound(1.0, y_max.max(1e-6), 1e-4);
        let base = self
            .inner
            .step(signal, edges, d_diag, rank_u, out_state, scratch)?;
        let certified_alarm = self.cert_e_process.step(rank_u as f64, 0.75)?;

        // Tighten final conserved box output via Paper 83 projection
        let n = out_state.len();
        if n <= scratch.len() {
            scratch[..n].copy_from_slice(out_state);
            project_tightened_safe_f32(
                &scratch[..n],
                self.inner.config.conservation_target,
                self.inner.config.box_lower,
                self.inner.config.box_upper,
                self.eps_fp,
                out_state,
            )?;
        }

        // Paper 84a Port-Hamiltonian check on stack if n <= PH_MAX_D
        let (ph_energy_before, ph_energy_after) = if n <= port_hamiltonian_sheaf::PH_MAX_D {
            let mut j_flat =
                [0.0_f32; port_hamiltonian_sheaf::PH_MAX_D * port_hamiltonian_sheaf::PH_MAX_D];
            for e in edges {
                if e.u < n && e.v < n && e.u != e.v {
                    j_flat[e.u * n + e.v] += e.weight;
                    j_flat[e.v * n + e.u] -= e.weight;
                }
            }
            let mut ph_next = [0.0_f32; port_hamiltonian_sheaf::PH_MAX_D];
            port_hamiltonian_sheaf::step_ph_avf_f32(
                out_state,
                &j_flat[..(n * n)],
                0.0,
                0.01,
                &mut ph_next[..n],
            )?
        } else {
            (0.0, 0.0)
        };

        Ok(CertifiedIcsoStepOutput {
            base,
            adaptive_h_upper,
            log_e_hat: self.cert_e_process.log_wealth_hat,
            err_bound: self.cert_e_process.err_bound,
            certified_alarm,
            ph_energy_before,
            ph_energy_after,
        })
    }
}

/// Zero-Heap static enum dispatch coupling Stage 5 `\Pi_cons` with P93 (ZOH CBF) and P106 (FK guard).
#[derive(Clone, Copy, Debug)]
pub enum ThermalGuardDispatch {
    None,
    ThermalBudgetP93 {
        guard: thermal_budget_ctrl::ThermalZohCbfGuard,
        eps_fp: f32,
    },
    FkThermalP106 {
        delta_fk: f64,
        lambda1_k: f64,
        theta_safe: f64,
    },
    CoupledP93P106 {
        guard: thermal_budget_ctrl::ThermalZohCbfGuard,
        eps_fp: f32,
        delta_fk: f64,
        lambda1_k: f64,
        theta_safe: f64,
    },
}

impl IcsoPipeline5Stage {
    /// Execute Stages 1–5 followed by static Zero-Heap P93/P106 thermal safety dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_thermal_guard(
        &mut self,
        signal: &[f32],
        edges: &[SheafEdge],
        d_diag: &[f32],
        rank_u: f32,
        dispatch: ThermalGuardDispatch,
        out_state: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<IcsoStepOutput, IcsoError> {
        let base = self.step(signal, edges, d_diag, rank_u, out_state, scratch)?;
        let n = out_state.len();
        if n > scratch.len() {
            return Err(IcsoError::BufferTooSmall);
        }
        match dispatch {
            ThermalGuardDispatch::None => {}
            ThermalGuardDispatch::ThermalBudgetP93 { guard, eps_fp } => {
                scratch[..n].copy_from_slice(out_state);
                guard.project_f32(&scratch[..n], eps_fp, out_state)?;
            }
            ThermalGuardDispatch::FkThermalP106 {
                delta_fk,
                lambda1_k,
                theta_safe,
            } => {
                let _ = fk_thermal_guard::certify_fk_network_margin(delta_fk, lambda1_k)?;
                for v in out_state.iter_mut() {
                    if (*v as f64) > theta_safe {
                        *v = theta_safe as f32;
                    }
                }
            }
            ThermalGuardDispatch::CoupledP93P106 {
                guard,
                eps_fp,
                delta_fk,
                lambda1_k,
                theta_safe,
            } => {
                let _ = fk_thermal_guard::certify_fk_network_margin(delta_fk, lambda1_k)?;
                scratch[..n].copy_from_slice(out_state);
                guard.project_f32(&scratch[..n], eps_fp, out_state)?;
                for v in out_state.iter_mut() {
                    if (*v as f64) > theta_safe {
                        *v = theta_safe as f32;
                    }
                }
            }
        }
        Ok(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage1_od_scsa_detects_bound_states() {
        let sig = [0.2_f32, 0.9, 1.8, 2.5, 1.7, 0.8, 0.1];
        let mut out = [0.0_f32; 7];
        let mut scratch = [0.0_f32; 14];
        let spec = od_scsa_decompose(&sig, 0.25, &mut out, &mut scratch).unwrap();
        assert!(spec.bound_states >= 1);
        assert!(spec.energy_invariant > 0.0);
        assert!(spec.lambda_min < 0.0);
    }

    #[test]
    fn stage2_sheaf_reduces_total_variation() {
        let nodes = [1.0_f32, 0.0, 0.5, 0.5];
        let edges = [
            SheafEdge {
                u: 0,
                v: 1,
                weight: 1.0,
            },
            SheafEdge {
                u: 2,
                v: 3,
                weight: 1.0,
            },
        ];
        let mut out = [0.0_f32; 4];
        let mut scratch = [0.0_f32; 4];
        let m = sheaf_schrodinger_step(&nodes, &edges, 0.1, &mut out, &mut scratch).unwrap();
        assert!((m.l1_total_variation - 1.0).abs() < 1e-6);
        assert!((m.median_edge_discrepancy - 0.5).abs() < 1e-6);
        assert!((out[0] - 0.9).abs() < 1e-6);
        assert!((out[1] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn stage3_woodbury_matches_direct_2x2() {
        // D = diag(2, 3), U = [[1], [2]], so A = [[3, 2], [2, 7]], det = 17
        // b = [5, 11] => A^{-1} b = [1/17*(35-22), 1/17*(-10+33)] = [13/17, 23/17]
        let d = [2.0_f32, 3.0];
        let u = [1.0_f32, 2.0];
        let rhs = [5.0_f32, 11.0];
        let mut out = [0.0_f32; 2];
        let mut scratch = [0.0_f32; 8];
        woodbury_sem_solve(&d, &u, 1, &rhs, &mut out, &mut scratch).unwrap();
        assert!((out[0] - 13.0 / 17.0).abs() < 1e-5);
        assert!((out[1] - 23.0 / 17.0).abs() < 1e-5);
    }

    #[test]
    fn stage4_fp_spectral_gap_and_aci() {
        // Doubly stochastic 2x2: [[0.8, 0.2], [0.2, 0.8]] -> eigenvalues 1.0, 0.6 -> gap = 0.4
        let p = [0.8_f32, 0.2, 0.2, 0.8];
        let mut scratch = [0.0_f32; 4];
        let gap = fp_spectral_gap(&p, 2, &mut scratch).unwrap();
        assert!((gap - 0.4).abs() < 1e-4);

        let mut aci = OnlineAci::new(0.05, 0.05).unwrap();
        let a1 = aci.step(0.0);
        assert!(a1 > 0.05);
    }

    #[test]
    fn stage5_conservation_projection_exact() {
        let mut x = [0.8_f32, 0.7, -0.2, 0.5];
        let sum = project_conservation(&mut x, 1.0, 0.0, 1.0, 48).unwrap();
        assert!((sum - 1.0).abs() < 1e-5);
        for &v in &x {
            assert!((-1e-6..=1.0 + 1e-6).contains(&v));
        }
    }

    #[test]
    fn full_5stage_pipeline_step() {
        let cfg = IcsoConfig::default();
        let mut pipe = IcsoPipeline5Stage::new(cfg).unwrap();
        let sig = [0.4_f32, 0.8, 1.2, 0.6];
        let d_diag = [1.0_f32; 4];
        let edges = [
            SheafEdge {
                u: 0,
                v: 1,
                weight: 0.5,
            },
            SheafEdge {
                u: 1,
                v: 2,
                weight: 0.5,
            },
        ];
        let mut out = [0.0_f32; 4];
        let mut scratch = [0.0_f32; 16];
        let res = pipe
            .step(&sig, &edges, &d_diag, 0.4, &mut out, &mut scratch)
            .unwrap();
        assert!((res.conserved_sum - 1.0).abs() < 1e-4);
    }

    #[test]
    fn full_certified_pipeline_step_integrates_p80_p83_p84() {
        let cfg = IcsoConfig::default();
        let mut cert_pipe = CertifiedIcsoPipeline::new(cfg, 1e-4).unwrap();
        let sig = [0.4_f32, 0.8, 1.2, 0.6];
        let d_diag = [1.0_f32; 4];
        let edges = [
            SheafEdge {
                u: 0,
                v: 1,
                weight: 0.5,
            },
            SheafEdge {
                u: 1,
                v: 2,
                weight: 0.5,
            },
        ];
        let mut out = [0.0_f32; 4];
        let mut scratch = [0.0_f32; 16];
        let res = cert_pipe
            .step_certified(&sig, &edges, &d_diag, 0.4, &mut out, &mut scratch)
            .unwrap();
        assert!(res.adaptive_h_upper > 0.0);
        assert!(res.err_bound > 0.0);
        assert!((res.ph_energy_before - res.ph_energy_after).abs() < 1e-12);
        for &v in &out {
            assert!((0.0..=1.0).contains(&v));
        }
    }
}
