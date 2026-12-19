// SPDX-License-Identifier: MIT OR Apache-2.0
//! `sheaf_monarch.rs`: Matrix-Free Sheaf-Monarch Operator (`#![no_std]`, Zero-Heap).
//!
//! Implements `W_SM x = (P B_2 P^T B_1 + L_F) x` for `n = b * b` in `O(n^{1.5})`
//! without materializing dense `n x n` matrices.

use crate::SheafEdge;
use icso_core::IcsoError;

/// Sheaf-Monarch operator on `n = block_size * block_size` nodes.
pub struct SheafMonarchOperator<'a> {
    pub block_size: usize,
    /// `block_size` blocks, each `block_size x block_size` row-major (`len = b^3 = n^{1.5}`).
    pub b1_blocks: &'a [f32],
    pub b2_blocks: &'a [f32],
    pub edges: &'a [SheafEdge],
    pub lambda_sheaf: f32,
}

impl<'a> SheafMonarchOperator<'a> {
    pub fn dim(&self) -> usize {
        self.block_size * self.block_size
    }

    /// Apply `W_SM x = P B_2 P^T B_1 x + lambda_sheaf * L_F x` in-place via `scratch` (`>= 2 * n`).
    pub fn gemv(&self, x: &[f32], out: &mut [f32], scratch: &mut [f32]) -> Result<(), IcsoError> {
        let b = self.block_size;
        let n = b * b;
        if b == 0
            || x.len() != n
            || out.len() != n
            || self.b1_blocks.len() != b * n
            || self.b2_blocks.len() != b * n
        {
            return Err(IcsoError::InvalidDimension);
        }
        if scratch.len() < 2 * n {
            return Err(IcsoError::BufferTooSmall);
        }

        let (tmp1, tmp2) = scratch.split_at_mut(n);
        let tmp2 = &mut tmp2[..n];

        // 1. Block-diagonal B_1 * x -> tmp1
        for blk in 0..b {
            let mat = &self.b1_blocks[blk * b * b..(blk + 1) * b * b];
            let x_blk = &x[blk * b..(blk + 1) * b];
            let y_blk = &mut tmp1[blk * b..(blk + 1) * b];
            for r in 0..b {
                let mut acc = 0.0_f32;
                let row = &mat[r * b..(r + 1) * b];
                for c in 0..b {
                    acc += row[c] * x_blk[c];
                }
                y_blk[r] = acc;
            }
        }

        // 2. Transpose permutation P^T (b x b -> b x b): tmp2[c * b + r] = tmp1[r * b + c]
        for r in 0..b {
            for c in 0..b {
                tmp2[c * b + r] = tmp1[r * b + c];
            }
        }

        // 3. Block-diagonal B_2 * tmp2 -> tmp1
        for blk in 0..b {
            let mat = &self.b2_blocks[blk * b * b..(blk + 1) * b * b];
            let x_blk = &tmp2[blk * b..(blk + 1) * b];
            let y_blk = &mut tmp1[blk * b..(blk + 1) * b];
            for r in 0..b {
                let mut acc = 0.0_f32;
                let row = &mat[r * b..(r + 1) * b];
                for c in 0..b {
                    acc += row[c] * x_blk[c];
                }
                y_blk[r] = acc;
            }
        }

        // 4. Permutation P back to out: out[r * b + c] = tmp1[c * b + r]
        for r in 0..b {
            for c in 0..b {
                out[r * b + c] = tmp1[c * b + r];
            }
        }

        // 5. Add Sheaf Laplacian lambda_sheaf * L_F * x
        if self.lambda_sheaf != 0.0 {
            for e in self.edges {
                if e.u >= n || e.v >= n {
                    return Err(IcsoError::InvalidDimension);
                }
                let flux = self.lambda_sheaf * e.weight * (x[e.u] - x[e.v]);
                out[e.u] += flux;
                out[e.v] -= flux;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheaf_monarch_identity_blocks_plus_laplacian() {
        // b = 2 => n = 4; B1 = I, B2 = I => P I P^T I x = x
        let id_block = [1.0_f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let edges = [SheafEdge {
            u: 0,
            v: 1,
            weight: 1.0,
        }];
        let op = SheafMonarchOperator {
            block_size: 2,
            b1_blocks: &id_block,
            b2_blocks: &id_block,
            edges: &edges,
            lambda_sheaf: 0.5,
        };
        let x = [2.0_f32, 0.0, 1.0, 3.0];
        let mut out = [0.0_f32; 4];
        let mut scratch = [0.0_f32; 8];
        op.gemv(&x, &mut out, &mut scratch).unwrap();
        assert!((out[0] - 3.0).abs() < 1e-5);
        assert!((out[1] - (-1.0)).abs() < 1e-5);
        assert!((out[2] - 1.0).abs() < 1e-5);
        assert!((out[3] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn sheaf_monarch_non_identity_and_error_cases() {
        // b = 2, n = 4; B1 scales blk0 by 2, blk1 by 3; B2 = I => P B2 P^T B1 x = B1 x
        let b1 = [2.0_f32, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 3.0];
        let b2 = [1.0_f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let op = SheafMonarchOperator {
            block_size: 2,
            b1_blocks: &b1,
            b2_blocks: &b2,
            edges: &[],
            lambda_sheaf: 0.0,
        };
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let mut out = [0.0_f32; 4];
        let mut scratch = [0.0_f32; 8];
        op.gemv(&x, &mut out, &mut scratch).unwrap();
        assert_eq!(out, [2.0, 4.0, 9.0, 12.0]);

        let mut small_scratch = [0.0_f32; 4];
        assert_eq!(
            op.gemv(&x, &mut out, &mut small_scratch),
            Err(IcsoError::BufferTooSmall)
        );
        assert_eq!(
            op.gemv(&[1.0; 3], &mut out, &mut scratch),
            Err(IcsoError::InvalidDimension)
        );
    }
}
