// SPDX-License-Identifier: MIT OR Apache-2.0
//! `icso-core`: `#![no_std]` zero-copy primitives, fixed-size ring buffers,
//! deterministic PRNG (`SEED = 42`), and configuration/error types for ICSO.

#![no_std]
#![forbid(unsafe_code)]

use core::fmt;

pub use core_ops::{
    CoreOpsError, DiscreteGradientPhOp, MatrixFreeOp, SafeProjection, SheafCsrView, SmoothLoss,
};

/// Default deterministic seed across the `*Core` and `ICSO` ecosystem.
pub const DEFAULT_SEED: u64 = 42;

/// Error variants for all zero-heap ICSO kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcsoError {
    /// Input slice or matrix dimensions do not match contract.
    InvalidDimension,
    /// Caller-supplied scratch or output buffer is smaller than required.
    BufferTooSmall,
    /// Matrix or capacitance system is singular / near-singular.
    SingularMatrix,
    /// System matrix is not Hurwitz (real eigenvalue >= 0).
    NonHurwitz,
    /// Fixed-point / integer lifting arithmetic exceeds safe dynamic range.
    OverflowRisk,
    /// Tightened safety or conservation projection is infeasible.
    InfeasibleProjection,
    /// Non-finite (`NaN`/`Inf`) or out-of-domain numerical value encountered.
    NumericalInstability,
    /// Invalid configuration parameter (e.g., `alpha <= 0` or `h <= 0`).
    InvalidConfig,
    /// Iterative solver did not converge within `max_iter`.
    NonConvergence,
}

impl From<CoreOpsError> for IcsoError {
    #[inline]
    fn from(err: CoreOpsError) -> Self {
        match err {
            CoreOpsError::InvalidDimension => Self::InvalidDimension,
            CoreOpsError::BufferTooSmall => Self::BufferTooSmall,
            CoreOpsError::NonHurwitz => Self::NonHurwitz,
            CoreOpsError::SingularMatrix => Self::SingularMatrix,
            CoreOpsError::NonConvergence => Self::NonConvergence,
            CoreOpsError::InvalidConfig => Self::InvalidConfig,
            CoreOpsError::NumericalInstability => Self::NumericalInstability,
        }
    }
}

impl fmt::Display for IcsoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension => write!(f, "invalid input dimension"),
            Self::BufferTooSmall => write!(f, "caller-provided buffer too small"),
            Self::SingularMatrix => write!(f, "singular or ill-conditioned matrix"),
            Self::NonHurwitz => write!(f, "system matrix is not Hurwitz"),
            Self::OverflowRisk => write!(f, "arithmetic overflow risk"),
            Self::InfeasibleProjection => write!(f, "infeasible tightened safety projection"),
            Self::NumericalInstability => write!(f, "numerical instability (non-finite value)"),
            Self::InvalidConfig => write!(f, "invalid ICSO configuration"),
            Self::NonConvergence => write!(f, "iterative solver failed to converge"),
        }
    }
}

/// Global configuration for the 5-stage ICSO operator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcsoConfig {
    /// Deterministic PRNG seed (default: `42`).
    pub seed: u64,
    /// Target miscoverage / false-alarm level for ACI & Rank e-process (`0 < alpha < 1`).
    pub alpha: f32,
    /// Step size for Online Adaptive Conformal Inference (ACI).
    pub gamma_aci: f32,
    /// Semiclassical Planck parameter `h > 0` for Stage 1 OD-SCSA.
    pub schrodinger_h: f32,
    /// Diffusion time step `dt > 0` for Stage 2 Sheaf-Schrödinger.
    pub sheaf_dt: f32,
    /// Sheaf regularization weight `lambda >= 0` for Stage 3 SEM-PCA-Sheaf.
    pub lambda_sheaf: f32,
    /// Conservation target sum for Stage 5 projection.
    pub conservation_target: f32,
    /// Lower box bound for Stage 5 conservation projection.
    pub box_lower: f32,
    /// Upper box bound for Stage 5 conservation projection.
    pub box_upper: f32,
    /// Maximum iterations for iterative projections/solvers.
    pub max_iter: usize,
    /// Convergence tolerance.
    pub tol: f32,
}

impl Default for IcsoConfig {
    fn default() -> Self {
        Self {
            seed: DEFAULT_SEED,
            alpha: 0.05,
            gamma_aci: 0.05,
            schrodinger_h: 0.25,
            sheaf_dt: 0.05,
            lambda_sheaf: 0.10,
            conservation_target: 1.0,
            box_lower: 0.0,
            box_upper: 1.0,
            max_iter: 64,
            tol: 1e-6,
        }
    }
}

impl IcsoConfig {
    /// Validate configuration invariants without allocating.
    pub fn validate(&self) -> Result<(), IcsoError> {
        if !(self.alpha > 0.0 && self.alpha < 1.0)
            || !(self.gamma_aci > 0.0 && self.gamma_aci <= 1.0)
            || !(self.schrodinger_h > 0.0 && self.schrodinger_h.is_finite())
            || !(self.sheaf_dt >= 0.0 && self.sheaf_dt.is_finite())
            || !(self.lambda_sheaf >= 0.0 && self.lambda_sheaf.is_finite())
            || !self.box_lower.is_finite()
            || !self.box_upper.is_finite()
            || self.box_lower > self.box_upper
            || self.max_iter == 0
            || !(self.tol > 0.0 && self.tol.is_finite())
        {
            return Err(IcsoError::InvalidConfig);
        }
        Ok(())
    }
}

/// Zero-copy borrowed row-major 2D matrix view.
#[derive(Clone, Copy, Debug)]
pub struct MatrixView<'a, T> {
    pub data: &'a [T],
    pub rows: usize,
    pub cols: usize,
}

impl<'a, T> MatrixView<'a, T> {
    /// Construct a validated row-major view.
    pub fn new(data: &'a [T], rows: usize, cols: usize) -> Result<Self, IcsoError> {
        let expected = rows.checked_mul(cols).ok_or(IcsoError::InvalidDimension)?;
        if data.len() != expected || rows == 0 || cols == 0 {
            return Err(IcsoError::InvalidDimension);
        }
        Ok(Self { data, rows, cols })
    }

    #[inline]
    pub fn row(&self, r: usize) -> Result<&'a [T], IcsoError> {
        if r >= self.rows {
            return Err(IcsoError::InvalidDimension);
        }
        let start = r * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Option<&T> {
        if r < self.rows && c < self.cols {
            self.data.get(r * self.cols + c)
        } else {
            None
        }
    }
}

/// Zero-copy mutable row-major 2D matrix view.
#[derive(Debug)]
pub struct MatrixMutView<'a, T> {
    pub data: &'a mut [T],
    pub rows: usize,
    pub cols: usize,
}

impl<'a, T> MatrixMutView<'a, T> {
    pub fn new(data: &'a mut [T], rows: usize, cols: usize) -> Result<Self, IcsoError> {
        let expected = rows.checked_mul(cols).ok_or(IcsoError::InvalidDimension)?;
        if data.len() != expected || rows == 0 || cols == 0 {
            return Err(IcsoError::InvalidDimension);
        }
        Ok(Self { data, rows, cols })
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> Result<&mut [T], IcsoError> {
        if r >= self.rows {
            return Err(IcsoError::InvalidDimension);
        }
        let start = r * self.cols;
        Ok(&mut self.data[start..start + self.cols])
    }
}

/// Fixed-capacity stack/inline ring buffer alias for Zero-Heap streaming telemetry.
pub type FixedRingBuffer<T, const N: usize> = RingBuffer<T, N>;

/// Fixed-capacity stack/inline ring buffer for Zero-Heap streaming telemetry.
#[derive(Clone, Debug)]
pub struct RingBuffer<T: Copy, const N: usize> {
    buf: [T; N],
    head: usize,
    len: usize,
}

impl<T: Copy, const N: usize> RingBuffer<T, N> {
    /// Create a new ring buffer filled with `init` values.
    pub const fn new(init: T) -> Self {
        Self {
            buf: [init; N],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len == N
    }

    /// Push a value, overwriting the oldest item if full.
    #[inline]
    pub fn push(&mut self, value: T) {
        if N == 0 {
            return;
        }
        self.buf[self.head] = value;
        self.head = (self.head + 1) % N;
        if self.len < N {
            self.len += 1;
        }
    }

    /// Clear logical length without heap deallocation.
    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Return the `i`-th oldest element (`0 <= i < len`).
    #[inline]
    pub fn get_chronological(&self, idx: usize) -> Option<T> {
        if idx >= self.len || N == 0 {
            return None;
        }
        let oldest = if self.len < N { 0 } else { self.head };
        Some(self.buf[(oldest + idx) % N])
    }

    /// Copy elements in chronological order into `out` (`out.len() >= self.len()`).
    pub fn copy_chronological(&self, out: &mut [T]) -> Result<usize, IcsoError> {
        if out.len() < self.len {
            return Err(IcsoError::BufferTooSmall);
        }
        for (i, dst) in out.iter_mut().take(self.len).enumerate() {
            if let Some(v) = self.get_chronological(i) {
                *dst = v;
            }
        }
        Ok(self.len)
    }
}

impl<const N: usize> RingBuffer<f32, N> {
    /// Compute arithmetic mean of active elements in-place.
    pub fn mean_f32(&self) -> f32 {
        if self.len == 0 {
            return 0.0;
        }
        let mut acc = 0.0_f64;
        for i in 0..self.len {
            if let Some(v) = self.get_chronological(i) {
                acc += v as f64;
            }
        }
        (acc / (self.len as f64)) as f32
    }
}

/// Deterministic `#![no_std]` SplitMix64 PRNG (default `SEED = 42`).
#[derive(Clone, Copy, Debug)]
pub struct DeterministicRng {
    state: u64,
}

impl Default for DeterministicRng {
    fn default() -> Self {
        Self::new(DEFAULT_SEED)
    }
}

impl DeterministicRng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32) * (1.0 / 16_777_216.0)
    }
}

/// Optional high-memory 3D CFD coupling hook (`#[cfg(feature = "cfd3d")]`).
/// Kept gated so default builds remain well under `Peak RSS <= 150.0 MiB`.
#[cfg(feature = "cfd3d")]
pub mod cfd3d_hook {
    use super::IcsoError;

    /// Descriptor for optional 3D LBM-LES / CFD coupling `[WIP]`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Cfd3dCouplingSpec {
        pub nx: usize,
        pub ny: usize,
        pub nz: usize,
        pub dt: f32,
    }

    /// Wake boundary condition mapped from ICSO Stage-5 conserved setpoints `[WIP]`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Cfd3dWakeBoundary {
        pub u_hub: f32,
        pub ti_hub: f32,
        pub yaw_rad: f32,
        pub ct: f32,
    }

    impl Cfd3dCouplingSpec {
        /// 76 bytes/cell SoA D3Q19 estimate aligned with AnemoCore `cfd3d`.
        pub const fn estimated_bytes(&self) -> usize {
            self.nx
                .saturating_mul(self.ny)
                .saturating_mul(self.nz)
                .saturating_mul(76)
        }

        pub fn validate(&self) -> Result<(), IcsoError> {
            if self.nx < 4 || self.ny < 4 || self.nz < 4 || !(self.dt > 0.0 && self.dt.is_finite())
            {
                return Err(IcsoError::InvalidConfig);
            }
            Ok(())
        }
    }

    /// Map Stage-5 conserved setpoints (`>= 4` channels) to a 3D CFD actuator-disk boundary `[WIP]`.
    pub fn from_icso_setpoint(
        setpoint: &[f32],
        spec: &Cfd3dCouplingSpec,
    ) -> Result<Cfd3dWakeBoundary, IcsoError> {
        spec.validate()?;
        if setpoint.len() < 4 {
            return Err(IcsoError::InvalidDimension);
        }
        for &v in &setpoint[..4] {
            if !v.is_finite() {
                return Err(IcsoError::NumericalInstability);
            }
        }
        Ok(Cfd3dWakeBoundary {
            u_hub: (4.0 + 16.0 * setpoint[0]).clamp(3.0, 25.0),
            ti_hub: (0.02 + 0.25 * setpoint[1]).clamp(0.01, 0.35),
            yaw_rad: ((setpoint[2] - 0.5) * 0.7).clamp(-0.52, 0.52),
            ct: (0.2 + 0.7 * setpoint[3]).clamp(0.05, 0.95),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_overwrites_chronologically() {
        let mut rb: RingBuffer<f32, 3> = RingBuffer::new(0.0);
        rb.push(1.0);
        rb.push(2.0);
        rb.push(3.0);
        rb.push(4.0);
        assert_eq!(rb.len(), 3);
        let mut out = [0.0_f32; 3];
        let n = rb.copy_chronological(&mut out).unwrap();
        assert_eq!(n, 3);
        assert_eq!(out, [2.0, 3.0, 4.0]);
        assert!((rb.mean_f32() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn deterministic_rng_seed_42_reproducible() {
        let mut r1 = DeterministicRng::default();
        let mut r2 = DeterministicRng::new(DEFAULT_SEED);
        for _ in 0..16 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
    }

    #[test]
    fn matrix_view_bounds() {
        let data = [1.0_f32, 2.0, 3.0, 4.0];
        let mv = MatrixView::new(&data, 2, 2).unwrap();
        assert_eq!(mv.row(1).unwrap(), &[3.0, 4.0]);
        assert!(mv.row(2).is_err());
    }

    #[cfg(feature = "cfd3d")]
    #[test]
    fn cfd3d_hook_maps_conserved_setpoints() {
        let spec = cfd3d_hook::Cfd3dCouplingSpec {
            nx: 64,
            ny: 32,
            nz: 32,
            dt: 0.01,
        };
        assert_eq!(spec.estimated_bytes(), 64 * 32 * 32 * 76);
        let wb = cfd3d_hook::from_icso_setpoint(&[0.5, 0.2, 0.5, 0.5], &spec).unwrap();
        assert!((wb.u_hub - 12.0).abs() < 1e-5);
        assert!(wb.yaw_rad.abs() < 1e-6);

        let bad_spec = cfd3d_hook::Cfd3dCouplingSpec {
            nx: 2,
            ny: 32,
            nz: 32,
            dt: 0.01,
        };
        assert_eq!(bad_spec.validate(), Err(IcsoError::InvalidConfig));
        assert_eq!(
            cfd3d_hook::from_icso_setpoint(&[0.5, 0.2], &spec),
            Err(IcsoError::InvalidDimension)
        );
        assert_eq!(
            cfd3d_hook::from_icso_setpoint(&[0.5, f32::NAN, 0.5, 0.5], &spec),
            Err(IcsoError::NumericalInstability)
        );

        let bad_dt = cfd3d_hook::Cfd3dCouplingSpec {
            nx: 8,
            ny: 8,
            nz: 8,
            dt: 0.0,
        };
        assert_eq!(bad_dt.validate(), Err(IcsoError::InvalidConfig));
        let nan_dt = cfd3d_hook::Cfd3dCouplingSpec {
            nx: 8,
            ny: 8,
            nz: 8,
            dt: f32::NAN,
        };
        assert_eq!(nan_dt.validate(), Err(IcsoError::InvalidConfig));

        let clamped = cfd3d_hook::from_icso_setpoint(&[10.0, -5.0, 5.0, 5.0], &spec).unwrap();
        assert!((clamped.u_hub - 25.0).abs() < 1e-6);
        assert!((clamped.ti_hub - 0.01).abs() < 1e-6);
        assert!((clamped.yaw_rad - 0.52).abs() < 1e-6);
        assert!((clamped.ct - 0.95).abs() < 1e-6);
    }
}
