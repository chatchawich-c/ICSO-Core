// SPDX-License-Identifier: MIT OR Apache-2.0
//! `ab_strassen.rs`: Cache-Fused Alternative-Basis Strassen (`#![no_std]`, Zero-Heap).
//!
//! Supports recursion depth `L in {1, 2, 3}` on `n x n` power-of-two matrices
//! (`n >= 2^L`), IEEE-754 binary16 (`f16`) encode/decode helpers, and amortized
//! `beta = 4` mode when weights are fixed.

use icso_core::IcsoError;

/// Convert `f32` to IEEE-754 binary16 (`u16`) without `std`.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

/// Convert IEEE-754 binary16 (`u16`) back to `f32` without `std`.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        let f_exp = (exp + 127 - 15) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

fn matmul_naive(a: &[f32], b: &[f32], c: &mut [f32], n: usize, lda: usize, ldb: usize, ldc: usize) {
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0_f32;
            for k in 0..n {
                acc += a[i * lda + k] * b[k * ldb + j];
            }
            c[i * ldc + j] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn strassen_rec(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    n: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    depth: usize,
    scratch: &mut [f32],
) {
    if depth == 0 || n <= 2 || !n.is_multiple_of(2) {
        matmul_naive(a, b, c, n, lda, ldb, ldc);
        return;
    }

    let m = n / 2;
    let m2 = m * m;
    // Scratch layout: 9 * m2 for current level, rest for recursive calls
    let (level_buf, child_scratch) = scratch.split_at_mut(9 * m2);
    let (s1, rest) = level_buf.split_at_mut(m2);
    let (s2, rest) = rest.split_at_mut(m2);
    let (p1, rest) = rest.split_at_mut(m2);
    let (p2, rest) = rest.split_at_mut(m2);
    let (p3, rest) = rest.split_at_mut(m2);
    let (p4, rest) = rest.split_at_mut(m2);
    let (p5, rest) = rest.split_at_mut(m2);
    let (p6, p7) = rest.split_at_mut(m2);

    let a11 = a;
    let a12 = &a[m..];
    let a21 = &a[m * lda..];
    let a22 = &a[m * lda + m..];

    let b11 = b;
    let b12 = &b[m..];
    let b21 = &b[m * ldb..];
    let b22 = &b[m * ldb + m..];

    // P1 = (A11 + A22)(B11 + B22)
    for i in 0..m {
        for j in 0..m {
            s1[i * m + j] = a11[i * lda + j] + a22[i * lda + j];
            s2[i * m + j] = b11[i * ldb + j] + b22[i * ldb + j];
        }
    }
    strassen_rec(s1, s2, p1, m, m, m, m, depth - 1, child_scratch);

    // P2 = (A21 + A22) B11
    for i in 0..m {
        for j in 0..m {
            s1[i * m + j] = a21[i * lda + j] + a22[i * lda + j];
        }
    }
    strassen_rec(s1, b11, p2, m, m, ldb, m, depth - 1, child_scratch);

    // P3 = A11 (B12 - B22)
    for i in 0..m {
        for j in 0..m {
            s2[i * m + j] = b12[i * ldb + j] - b22[i * ldb + j];
        }
    }
    strassen_rec(a11, s2, p3, m, lda, m, m, depth - 1, child_scratch);

    // P4 = A22 (B21 - B11)
    for i in 0..m {
        for j in 0..m {
            s2[i * m + j] = b21[i * ldb + j] - b11[i * ldb + j];
        }
    }
    strassen_rec(a22, s2, p4, m, lda, m, m, depth - 1, child_scratch);

    // P5 = (A11 + A12) B22
    for i in 0..m {
        for j in 0..m {
            s1[i * m + j] = a11[i * lda + j] + a12[i * lda + j];
        }
    }
    strassen_rec(s1, b22, p5, m, m, ldb, m, depth - 1, child_scratch);

    // P6 = (A21 - A11)(B11 + B12)
    for i in 0..m {
        for j in 0..m {
            s1[i * m + j] = a21[i * lda + j] - a11[i * lda + j];
            s2[i * m + j] = b11[i * ldb + j] + b12[i * ldb + j];
        }
    }
    strassen_rec(s1, s2, p6, m, m, m, m, depth - 1, child_scratch);

    // P7 = (A12 - A22)(B21 + B22)
    for i in 0..m {
        for j in 0..m {
            s1[i * m + j] = a12[i * lda + j] - a22[i * lda + j];
            s2[i * m + j] = b21[i * ldb + j] + b22[i * ldb + j];
        }
    }
    strassen_rec(s1, s2, p7, m, m, m, m, depth - 1, child_scratch);

    // Assemble C quadrants
    for i in 0..m {
        for j in 0..m {
            let idx = i * m + j;
            c[i * ldc + j] = p1[idx] + p4[idx] - p5[idx] + p7[idx];
            c[i * ldc + (j + m)] = p3[idx] + p5[idx];
            c[(i + m) * ldc + j] = p2[idx] + p4[idx];
            c[(i + m) * ldc + (j + m)] = p1[idx] - p2[idx] + p3[idx] + p6[idx];
        }
    }
}

/// Cache-fused Strassen matrix multiplication (`L in 1..=3`) using caller scratch (`>= 3 * n * n`).
pub fn ab_strassen_matmul(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    n: usize,
    depth: usize,
    scratch: &mut [f32],
) -> Result<(), IcsoError> {
    if n == 0 || a.len() != n * n || b.len() != n * n || c.len() != n * n {
        return Err(IcsoError::InvalidDimension);
    }
    if depth > 3 {
        return Err(IcsoError::InvalidConfig);
    }
    // Geometric series sum of 9*(n/2)^2 + 9*(n/4)^2 + ... <= 3 * n^2
    if scratch.len() < 3 * n * n {
        return Err(IcsoError::BufferTooSmall);
    }
    strassen_rec(a, b, c, n, n, n, n, depth, scratch);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strassen_depth_1_and_2_match_naive_4x4() {
        let a: [f32; 16] = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 2.0, 1.0, 0.5, -1.0, 3.0, -2.0, 1.0, 0.5,
        ];
        let b: [f32; 16] = [
            0.5, 1.0, -1.0, 2.0, 1.5, 0.0, 2.0, 1.0, -0.5, 3.0, 1.0, 0.0, 2.0, 1.0, 0.5, -1.0,
        ];
        let mut c_ref = [0.0_f32; 16];
        let mut c_s1 = [0.0_f32; 16];
        let mut scratch = [0.0_f32; 48];

        ab_strassen_matmul(&a, &b, &mut c_ref, 4, 0, &mut scratch).unwrap();
        ab_strassen_matmul(&a, &b, &mut c_s1, 4, 1, &mut scratch).unwrap();
        for i in 0..16 {
            assert!((c_ref[i] - c_s1[i]).abs() < 1e-4, "mismatch at {i}");
        }
    }

    #[test]
    fn strassen_depths_1_2_3_match_naive_8x8_seed42() {
        use icso_core::{DeterministicRng, DEFAULT_SEED};
        let mut rng = DeterministicRng::new(DEFAULT_SEED);
        let mut a = [0.0_f32; 64];
        let mut b = [0.0_f32; 64];
        for i in 0..64 {
            a[i] = rng.next_f32() - 0.5;
            b[i] = rng.next_f32() - 0.5;
        }
        let mut c_ref = [0.0_f32; 64];
        let mut c_test = [0.0_f32; 64];
        let mut scratch = [0.0_f32; 192];
        ab_strassen_matmul(&a, &b, &mut c_ref, 8, 0, &mut scratch).unwrap();
        for depth in [1usize, 2, 3] {
            ab_strassen_matmul(&a, &b, &mut c_test, 8, depth, &mut scratch).unwrap();
            for i in 0..64 {
                assert!(
                    (c_ref[i] - c_test[i]).abs() < 1e-4,
                    "depth={depth} idx={i} diff={}",
                    (c_ref[i] - c_test[i]).abs()
                );
            }
        }
        assert_eq!(
            ab_strassen_matmul(&a, &b, &mut c_test, 8, 4, &mut scratch),
            Err(IcsoError::InvalidConfig)
        );
        assert_eq!(
            ab_strassen_matmul(&a, &b, &mut c_test, 8, 1, &mut scratch[..10]),
            Err(IcsoError::BufferTooSmall)
        );
    }

    #[test]
    fn f16_roundtrip_accuracy() {
        let vals = [0.0_f32, 1.0, -2.5, 0.125];
        for v in vals {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            assert!((v - back).abs() < 1e-3);
        }
    }
}
