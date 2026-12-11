// SPDX-License-Identifier: MIT OR Apache-2.0
//! `icso-py`: Zero-copy NumPy `float32` PyO3 bindings with GIL release (`py.allow_threads`).

#![allow(clippy::useless_conversion)]

use icso_core::IcsoConfig;
use icso_op::{
    fp_spectral_gap, project_conservation, woodbury_sem_solve, IcsoPipeline5Stage, SheafEdge,
};
use icso_stats::{
    anderson_darling_pw, chatterjee_t_n, chatterjee_xi_n, fast_theil_sen, rank_e_process_sequence,
    spatial_median,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Step5Output<'py> = (Bound<'py, PyArray1<f32>>, usize, f32, f32, f64, bool, f32);

fn to_py_err(e: icso_core::IcsoError) -> PyErr {
    PyValueError::new_err(format!("{e}"))
}

#[pyfunction]
#[pyo3(signature = (signal, edge_u, edge_v, edge_w, d_diag, rank_u, alpha=0.05, schrodinger_h=0.25, conservation_target=1.0))]
#[allow(clippy::too_many_arguments)]
fn icso_step_5stage<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f32>,
    edge_u: PyReadonlyArray1<'py, usize>,
    edge_v: PyReadonlyArray1<'py, usize>,
    edge_w: PyReadonlyArray1<'py, f32>,
    d_diag: PyReadonlyArray1<'py, f32>,
    rank_u: f32,
    alpha: f32,
    schrodinger_h: f32,
    conservation_target: f32,
) -> PyResult<Step5Output<'py>> {
    let sig_s = signal.as_slice()?;
    let eu = edge_u.as_slice()?;
    let ev = edge_v.as_slice()?;
    let ew = edge_w.as_slice()?;
    let dd = d_diag.as_slice()?;
    if eu.len() != ev.len() || eu.len() != ew.len() {
        return Err(PyValueError::new_err("edge arrays length mismatch"));
    }

    let n = sig_s.len();
    let m = eu.len();
    let cfg = IcsoConfig {
        alpha,
        schrodinger_h,
        conservation_target,
        ..Default::default()
    };

    let (out_state, res) = py
        .allow_threads(
            || -> Result<(Vec<f32>, icso_op::IcsoStepOutput), icso_core::IcsoError> {
                let mut edges = Vec::with_capacity(m);
                for i in 0..m {
                    edges.push(SheafEdge {
                        u: eu[i],
                        v: ev[i],
                        weight: ew[i],
                    });
                }
                let mut out_state = vec![0.0_f32; n];
                let mut scratch = vec![0.0_f32; (2 * n).max(m)];
                let mut pipe = IcsoPipeline5Stage::new(cfg)?;
                let res = pipe.step(sig_s, &edges, dd, rank_u, &mut out_state, &mut scratch)?;
                Ok((out_state, res))
            },
        )
        .map_err(to_py_err)?;

    Ok((
        out_state.into_pyarray_bound(py),
        res.spectrum.bound_states,
        res.spectrum.energy_invariant,
        res.sheaf.l1_total_variation,
        res.e_wealth,
        res.alarm_triggered,
        res.conserved_sum,
    ))
}

#[pyfunction]
#[pyo3(signature = (x, y))]
fn chatterjee_xi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
) -> PyResult<(f32, f32)> {
    let xs = x.as_slice()?;
    let ys = y.as_slice()?;
    let n = xs.len();
    py.allow_threads(|| {
        let mut sf = vec![0.0_f32; n];
        let mut si = vec![0usize; 2 * n];
        let xi = chatterjee_xi_n(xs, ys, &mut sf, &mut si)?;
        let tn = chatterjee_t_n(xs, ys, &mut sf, &mut si)?;
        Ok((xi, tn))
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (x, y))]
fn py_fast_theil_sen<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    y: PyReadonlyArray1<'py, f32>,
) -> PyResult<(f32, f32)> {
    let xs = x.as_slice()?;
    let ys = y.as_slice()?;
    let n = xs.len();
    py.allow_threads(|| {
        let cap = (n * n.saturating_sub(1) / 2).min(16_384).max(n);
        let mut scratch = vec![0.0_f32; cap];
        fast_theil_sen(xs, ys, &mut scratch)
    })
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (points, max_iter=64, tol=1e-6))]
fn py_spatial_median<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f32>,
    max_iter: usize,
    tol: f32,
) -> PyResult<(Bound<'py, PyArray1<f32>>, usize)> {
    let shape = points.shape();
    let (n, d) = (shape[0], shape[1]);
    let slice = points.as_slice()?;
    let (out, iters) = py
        .allow_threads(|| {
            let mut out = vec![0.0_f32; d];
            let mut scratch = vec![0.0_f32; d];
            let iters = spatial_median(slice, n, d, &mut out, &mut scratch, max_iter, tol)?;
            Ok((out, iters))
        })
        .map_err(to_py_err)?;
    Ok((out.into_pyarray_bound(py), iters))
}

#[pyfunction]
#[pyo3(signature = (ranks_u, lambda_bet=0.75, alpha=0.05))]
fn py_rank_e_process<'py>(
    py: Python<'py>,
    ranks_u: PyReadonlyArray1<'py, f32>,
    lambda_bet: f32,
    alpha: f32,
) -> PyResult<(f64, bool)> {
    let s = ranks_u.as_slice()?;
    py.allow_threads(|| rank_e_process_sequence(s, lambda_bet, alpha))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (sorted_u, weight_power=1.0))]
fn py_anderson_darling_pw<'py>(
    py: Python<'py>,
    sorted_u: PyReadonlyArray1<'py, f32>,
    weight_power: f32,
) -> PyResult<f32> {
    let s = sorted_u.as_slice()?;
    py.allow_threads(|| anderson_darling_pw(s, weight_power))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (d_diag, u_mat, rhs))]
fn py_woodbury_sem_solve<'py>(
    py: Python<'py>,
    d_diag: PyReadonlyArray1<'py, f32>,
    u_mat: PyReadonlyArray2<'py, f32>,
    rhs: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let d = d_diag.as_slice()?;
    let u = u_mat.as_slice()?;
    let k = u_mat.shape()[1];
    let b = rhs.as_slice()?;
    let p = b.len();
    let out = py
        .allow_threads(|| {
            let mut out = vec![0.0_f32; p];
            let mut scratch = vec![0.0_f32; k * k + 2 * k];
            woodbury_sem_solve(d, u, k, b, &mut out, &mut scratch)?;
            Ok(out)
        })
        .map_err(to_py_err)?;
    Ok(out.into_pyarray_bound(py))
}

#[pyfunction]
#[pyo3(signature = (x, target_sum=1.0, lower=0.0, upper=1.0, max_iter=48))]
fn py_project_conservation<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f32>,
    target_sum: f32,
    lower: f32,
    upper: f32,
    max_iter: usize,
) -> PyResult<(Bound<'py, PyArray1<f32>>, f32)> {
    let xs = x.as_slice()?;
    let (out, sum) = py
        .allow_threads(|| {
            let mut out = xs.to_vec();
            let sum = project_conservation(&mut out, target_sum, lower, upper, max_iter)?;
            Ok((out, sum))
        })
        .map_err(to_py_err)?;
    Ok((out.into_pyarray_bound(py), sum))
}

#[pyfunction]
fn py_fp_spectral_gap<'py>(
    py: Python<'py>,
    transition: PyReadonlyArray2<'py, f32>,
) -> PyResult<f32> {
    let n = transition.shape()[0];
    let s = transition.as_slice()?;
    py.allow_threads(|| {
        let mut scratch = vec![0.0_f32; 2 * n];
        fp_spectral_gap(s, n, &mut scratch)
    })
    .map_err(to_py_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(icso_step_5stage, m)?)?;
    m.add_function(wrap_pyfunction!(chatterjee_xi, m)?)?;
    m.add_function(wrap_pyfunction!(py_fast_theil_sen, m)?)?;
    m.add_function(wrap_pyfunction!(py_spatial_median, m)?)?;
    m.add_function(wrap_pyfunction!(py_rank_e_process, m)?)?;
    m.add_function(wrap_pyfunction!(py_anderson_darling_pw, m)?)?;
    m.add_function(wrap_pyfunction!(py_woodbury_sem_solve, m)?)?;
    m.add_function(wrap_pyfunction!(py_project_conservation, m)?)?;
    m.add_function(wrap_pyfunction!(py_fp_spectral_gap, m)?)?;
    Ok(())
}
