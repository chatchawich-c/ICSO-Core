// SPDX-License-Identifier: MIT OR Apache-2.0
//! `icso-r`: CRAN-ready `extendr` bindings for ICSO (`icso-core`, `icso-op`, `icso-stats`).

use extendr_api::prelude::*;
use icso_core::IcsoConfig;
use icso_op::{project_conservation, IcsoPipeline5Stage, SheafEdge};
use icso_stats::{chatterjee_xi_n, fast_theil_sen, rank_e_process_sequence};

/// Run 5-stage ICSO operator step from R numeric vectors.
/// @export
#[extendr]
fn icso_step_5stage_r(
    signal: &[f64],
    edge_u: &[i32],
    edge_v: &[i32],
    edge_w: &[f64],
    d_diag: &[f64],
    rank_u: f64,
) -> List {
    let n = signal.len();
    let m = edge_u.len();
    let sig_f32: Vec<f32> = signal.iter().map(|&v| v as f32).collect();
    let dd_f32: Vec<f32> = d_diag.iter().map(|&v| v as f32).collect();
    let edges: Vec<SheafEdge> = (0..m)
        .map(|i| SheafEdge {
            u: edge_u[i].max(0) as usize,
            v: edge_v[i].max(0) as usize,
            weight: edge_w[i] as f32,
        })
        .collect();
    let mut out = vec![0.0_f32; n];
    let mut scratch = vec![0.0_f32; (2 * n).max(m)];
    let mut pipe = IcsoPipeline5Stage::new(IcsoConfig::default()).expect("valid default config");
    let res = pipe
        .step(&sig_f32, &edges, &dd_f32, rank_u as f32, &mut out, &mut scratch)
        .expect("icso step");
    let out_f64: Vec<f64> = out.into_iter().map(|v| v as f64).collect();
    list!(
        state = out_f64,
        bound_states = res.spectrum.bound_states as i32,
        energy_invariant = res.spectrum.energy_invariant as f64,
        l1_total_variation = res.sheaf.l1_total_variation as f64,
        e_wealth = res.e_wealth,
        alarm_triggered = res.alarm_triggered,
        conserved_sum = res.conserved_sum as f64
    )
}

/// Chatterjee rank correlation xi_n from R.
/// @export
#[extendr]
fn chatterjee_xi_r(x: &[f64], y: &[f64]) -> f64 {
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let yf: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let n = xf.len();
    let mut sf = vec![0.0_f32; n];
    let mut si = vec![0usize; 2 * n];
    chatterjee_xi_n(&xf, &yf, &mut sf, &mut si).unwrap_or(f32::NAN) as f64
}

/// Fast Theil-Sen (slope, intercept) from R.
/// @export
#[extendr]
fn fast_theil_sen_r(x: &[f64], y: &[f64]) -> Doubles {
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let yf: Vec<f32> = y.iter().map(|&v| v as f32).collect();
    let n = xf.len();
    let cap = (n * n.saturating_sub(1) / 2).min(16_384).max(n);
    let mut scratch = vec![0.0_f32; cap];
    let (s, b) = fast_theil_sen(&xf, &yf, &mut scratch).unwrap_or((f32::NAN, f32::NAN));
    Doubles::from_values([s as f64, b as f64])
}

/// Rank e-Process sequence evaluation from R.
/// @export
#[extendr]
fn rank_e_process_r(ranks_u: &[f64], lambda_bet: f64, alpha: f64) -> List {
    let uf: Vec<f32> = ranks_u.iter().map(|&v| v as f32).collect();
    let (wealth, rejected) = rank_e_process_sequence(&uf, lambda_bet as f32, alpha as f32)
        .unwrap_or((f64::NAN, false));
    list!(wealth = wealth, rejected = rejected)
}

/// Conservation projection from R.
/// @export
#[extendr]
fn project_conservation_r(x: &[f64], target_sum: f64) -> Doubles {
    let mut xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let _ = project_conservation(&mut xf, target_sum as f32, 0.0, 1.0, 48);
    Doubles::from_values(xf.into_iter().map(|v| v as f64))
}

/// Paper 81: Continuous Lyapunov stability margin from R.
/// @export
#[extendr]
fn lyapunov_margin_r(a_flat: &[f64], q_flat: &[f64], dim: i32) -> f64 {
    let d = dim.max(1) as usize;
    let mut p = vec![0.0_f64; d * d];
    if icso_op::lyapunov_bifurcation::solve_lyapunov_small(a_flat, q_flat, d, &mut p).is_err() {
        return f64::NAN;
    }
    icso_op::lyapunov_bifurcation::lyapunov_margin(a_flat, &p, d).unwrap_or(f64::NAN)
}

/// Paper 83: Certified finite-precision Log-e-Process from R.
/// @export
#[extendr]
fn certified_log_e_process_r(ranks_u: &[f64], lambda_bet: f64, alpha: f64) -> List {
    if let Ok(mut proc) = icso_op::certified_guard::CertifiedLogEProcess::new(alpha) {
        let mut rejected = false;
        for &u in ranks_u {
            match proc.step(u, lambda_bet) {
                Ok(r) => rejected |= r,
                Err(_) => return list!(log_wealth = f64::NAN, err_bound = f64::NAN, rejected = false),
            }
        }
        return list!(
            log_wealth = proc.log_wealth_hat,
            err_bound = proc.err_bound,
            rejected = rejected
        );
    }
    list!(log_wealth = f64::NAN, err_bound = f64::NAN, rejected = false)
}

/// Paper 83: Tightened safe conservation projection from R.
/// @export
#[extendr]
fn tightened_safe_projection_r(x: &[f64], target_sum: f64, eps_fp: f64) -> Doubles {
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let mut out = vec![0.0_f32; xf.len()];
    let _ = icso_op::certified_guard::project_tightened_safe_f32(
        &xf,
        target_sum as f32,
        0.0,
        1.0,
        eps_fp as f32,
        &mut out,
    );
    Doubles::from_values(out.into_iter().map(|v| v as f64))
}

/// Paper 84a: Discrete-Gradient AVF Port-Hamiltonian step from R.
/// @export
#[extendr]
fn ph_avf_step_r(z_k: &[f64], j_flat: &[f64], r_diag: f64, dt: f64) -> List {
    let zf: Vec<f32> = z_k.iter().map(|&v| v as f32).collect();
    let jf: Vec<f32> = j_flat.iter().map(|&v| v as f32).collect();
    let mut zn = vec![0.0_f32; zf.len()];
    match icso_op::port_hamiltonian_sheaf::step_ph_avf_f32(
        &zf,
        &jf,
        r_diag as f32,
        dt as f32,
        &mut zn,
    ) {
        Ok((h0, h1)) => list!(
            state = zn.into_iter().map(|v| v as f64).collect::<Vec<f64>>(),
            energy_before = h0,
            energy_after = h1
        ),
        Err(_) => list!(state = Vec::<f64>::new(), energy_before = f64::NAN, energy_after = f64::NAN),
    }
}

/// Paper 88: Antipodal zero-sum conservation energy floor from R.
/// @export
#[extendr]
fn antipodal_coincidence_r(left: &[f64], right: &[f64]) -> f64 {
    let n = left.len().min(right.len());
    let mut e = 0.0_f64;
    for i in 0..n {
        let s = left[i] + right[i];
        e += s * s;
    }
    e
}

/// Paper 93: Pontryagin closed-form thermal shadow-price derating from R.
/// @export
#[extendr]
fn pontryagin_shadow_derate_r(
    p_nom: f64,
    lambda_shadow: f64,
    thermal_sens: f64,
    p_min: f64,
    p_max: f64,
) -> f64 {
    icso_op::thermal_budget_ctrl::pontryagin_shadow_derate(
        p_nom,
        lambda_shadow,
        thermal_sens,
        p_min,
        p_max,
    )
    .unwrap_or(f64::NAN)
}

/// Paper 93: IEEE-754 tightened discrete ZOH CBF projection from R.
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn thermal_zoh_cbf_project_r(
    u_nom: &[f64],
    temp_curr_k: f64,
    temp_max_k: f64,
    temp_amb_nom_k: f64,
    delta_amb_k: f64,
    a_decay: f64,
    b_gain: f64,
    eps_fp: f64,
) -> Doubles {
    use icso_core::SafeProjection;
    let guard = icso_op::thermal_budget_ctrl::ThermalZohCbfGuard {
        temp_curr_k,
        temp_max_k,
        temp_amb_nom_k,
        delta_amb_k,
        a_decay,
        b_gain,
        u_min: 0.0,
        u_max: 1.0,
    };
    let mut out = vec![0.0_f64; u_nom.len()];
    if guard.project_in_place(u_nom, eps_fp, &mut out).is_err() {
        return Doubles::from_values(vec![f64::NAN; u_nom.len()]);
    }
    Doubles::from_values(out)
}

/// Paper 106: Semenov-Frank-Kamenetskii network bifurcation margin from R.
/// @export
#[extendr]
fn fk_network_margin_r(delta_fk: f64, lambda1_k: f64) -> f64 {
    icso_op::fk_thermal_guard::certify_fk_network_margin(delta_fk, lambda1_k).unwrap_or(f64::NAN)
}

/// Paper 106: Forward-invariant Pi_cons FK clamp from R.
/// @export
#[extendr]
fn pi_cons_fk_clamp_r(theta: &[f64], theta_safe: f64) -> Doubles {
    let mut out = theta.to_vec();
    if icso_op::fk_thermal_guard::pi_cons_fk_clamp(&mut out, theta_safe).is_err() {
        return Doubles::from_values(vec![f64::NAN; theta.len()]);
    }
    Doubles::from_values(out)
}

extendr_module! {
    mod icso;
    fn icso_step_5stage_r;
    fn chatterjee_xi_r;
    fn fast_theil_sen_r;
    fn rank_e_process_r;
    fn project_conservation_r;
    fn lyapunov_margin_r;
    fn certified_log_e_process_r;
    fn tightened_safe_projection_r;
    fn ph_avf_step_r;
    fn antipodal_coincidence_r;
    fn pontryagin_shadow_derate_r;
    fn thermal_zoh_cbf_project_r;
    fn fk_network_margin_r;
    fn pi_cons_fk_clamp_r;
}
