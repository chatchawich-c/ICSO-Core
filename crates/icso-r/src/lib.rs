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

extendr_module! {
    mod icso;
    fn icso_step_5stage_r;
    fn chatterjee_xi_r;
    fn fast_theil_sen_r;
    fn rank_e_process_r;
    fn project_conservation_r;
}
