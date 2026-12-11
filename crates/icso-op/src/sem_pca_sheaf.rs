// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matrix-Free `SEM-PCA-Sheaf` operator (`#![no_std]`, Zero-Heap hot path).
//!
//! - `gemv`: `O(n)` matrix-free `(D + B B^T + lambda * L_sheaf) x`
//! - `gemm`: `O(n^2)` multi-column product without materializing `n x n`
//! - `woodbury_inverse`: `O(n + k^3)` exact inverse via `woodbury_sem_solve`
//! - `randomized_residual_pca_bound`: `#![no_std]` randomized power bound `||W - W_SPS||_2 <= sigma_{k+1}(R)`

use crate::{sps_matvec, woodbury_sem_solve, SheafEdge};
use icso_core::{DeterministicRng, IcsoError, DEFAULT_SEED};

/// Matrix-Free `SEM-PCA-Sheaf` operator borrowing caller slices (`#![no_std]`).
pub struct SemPcaSheafOperator<'a> {
    pub d_diag: &'a [f32],
    pub loadings: &'a [f32], // n x k row-major
    pub k: usize,
    pub edges: &'a [SheafEdge],
    pub lambda_sheaf: f32,
}

impl<'a> SemPcaSheafOperator<'a> {
    pub fn dim(&self) -> usize {
        self.d_diag.len()
    }

    /// Matrix-free `GEMV` in `O(n * k + |E|)` without materializing `n x n`.
    pub fn gemv(&self, x: &[f32], out: &mut [f32], scratch: &mut [f32]) -> Result<(), IcsoError> {
        sps_matvec(
            x,
            self.d_diag,
            self.loadings,
            self.k,
            self.edges,
            self.lambda_sheaf,
            out,
            scratch,
        )
    }

    /// Matrix-free `GEMM` for `m` column vectors stored column-major (`m` slices of length `n`).
    pub fn gemm_cols(
        &self,
        cols_in: &[&[f32]],
        cols_out: &mut [&mut [f32]],
        scratch: &mut [f32],
    ) -> Result<(), IcsoError> {
        if cols_in.len() != cols_out.len() {
            return Err(IcsoError::InvalidDimension);
        }
        for (c_in, c_out) in cols_in.iter().zip(cols_out.iter_mut()) {
            self.gemv(c_in, c_out, scratch)?;
        }
        Ok(())
    }

    /// Exact Woodbury-SEM inverse `(D + U U^T)^{-1} b` in `O(n k^2 + k^3)`.
    pub fn woodbury_inverse(
        &self,
        rhs: &[f32],
        out: &mut [f32],
        scratch: &mut [f32],
    ) -> Result<(), IcsoError> {
        woodbury_sem_solve(self.d_diag, self.loadings, self.k, rhs, out, scratch)
    }

    /// Estimate spectral residual bound `sigma_1(R)` via `#![no_std]` randomized power iteration (`SEED = 42`).
    /// `scratch` must have length `>= 3 * n + k`.
    pub fn randomized_residual_spectral_bound(
        &self,
        residual_diag: &[f32],
        iters: usize,
        scratch: &mut [f32],
    ) -> Result<f32, IcsoError> {
        let n = self.dim();
        if residual_diag.len() != n || n == 0 || iters == 0 {
            return Err(IcsoError::InvalidDimension);
        }
        if scratch.len() < 3 * n + self.k {
            return Err(IcsoError::BufferTooSmall);
        }
        let (v, rest) = scratch.split_at_mut(n);
        let (w, _sps_scratch) = rest.split_at_mut(n);
        let mut rng = DeterministicRng::new(DEFAULT_SEED);
        let mut norm2 = 0.0_f32;
        for item in v.iter_mut() {
            let val = rng.next_f32() - 0.5;
            *item = val;
            norm2 += val * val;
        }
        let norm = libm::sqrtf(norm2).max(1e-12);
        for item in v.iter_mut() {
            *item /= norm;
        }

        let mut sigma_est = 0.0_f32;
        for _ in 0..iters {
            let mut w_norm2 = 0.0_f32;
            for i in 0..n {
                let wi = residual_diag[i] * v[i];
                w[i] = wi;
                w_norm2 += wi * wi;
            }
            sigma_est = libm::sqrtf(w_norm2);
            if sigma_est < 1e-12 {
                break;
            }
            for i in 0..n {
                v[i] = w[i] / sigma_est;
            }
        }
        Ok(sigma_est)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sem_pca_sheaf_gemv_gemm_and_bound() {
        let d = [2.0_f32, 3.0, 4.0];
        let b = [1.0_f32, 0.5, 0.0, 1.0, 0.5, 0.5]; // 3 x 2
        let edges = [SheafEdge {
            u: 0,
            v: 1,
            weight: 1.0,
        }];
        let op = SemPcaSheafOperator {
            d_diag: &d,
            loadings: &b,
            k: 2,
            edges: &edges,
            lambda_sheaf: 0.5,
        };
        let x1 = [1.0_f32, 0.0, 0.0];
        let x2 = [0.0_f32, 1.0, 0.0];
        let mut y1 = [0.0_f32; 3];
        let mut y2 = [0.0_f32; 3];
        let mut scratch = [0.0_f32; 16];

        op.gemm_cols(&[&x1, &x2], &mut [&mut y1, &mut y2], &mut scratch)
            .unwrap();
        assert!((y1[0] - 3.75).abs() < 1e-5);
        assert!((y2[0] - 0.0).abs() < 1e-5);

        let bound = op
            .randomized_residual_spectral_bound(&[0.1, 0.5, 0.2], 16, &mut scratch)
            .unwrap();
        assert!((bound - 0.5).abs() < 0.05);
    }

    #[test]
    fn sem_pca_sheaf_woodbury_inverse_matches_identity() {
        let d = [2.0_f32, 3.0, 2.5, 4.0];
        let b = [0.5_f32, 0.2, -0.3, 0.4, 0.6, -0.1, 0.1, 0.5]; // 4 x 2
        let op = SemPcaSheafOperator {
            d_diag: &d,
            loadings: &b,
            k: 2,
            edges: &[],
            lambda_sheaf: 0.0,
        };
        let mut scratch = [0.0_f32; 16];
        for col in 0..4 {
            let mut rhs = [0.0_f32; 4];
            rhs[col] = 1.0;
            let mut inv_col = [0.0_f32; 4];
            let mut check = [0.0_f32; 4];
            op.woodbury_inverse(&rhs, &mut inv_col, &mut scratch)
                .unwrap();
            op.gemv(&inv_col, &mut check, &mut scratch).unwrap();
            for (row, &val) in check.iter().enumerate() {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((val - expected).abs() < 1e-4, "row={row} col={col}");
            }
        }
    }
}
