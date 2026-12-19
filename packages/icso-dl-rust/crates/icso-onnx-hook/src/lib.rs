//! Zero-CUDA ONNX Runtime lifecycle hooks, CRC32 fail-closed verifier, and tightened safe projection.

use icso_micro_nn::crc32_ieee;

pub const HOOK_STATUS: &str = "contract_zero_cuda";
pub const SEED: u64 = 42;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OnnxHookError {
    ChecksumMismatch { expected: u32, actual: u32 },
    ShapeMismatch { expected: usize, got: usize },
    NonFiniteInput(usize),
    NonFiniteOutput(usize),
    InvalidBounds(usize),
    SessionError(&'static str),
}

/// Fail-closed IEEE 802.3 CRC32 verification before loading an `.onnx` model payload.
pub fn verify_onnx_checksum(bytes: &[u8], expected_crc32: u32) -> Result<u32, OnnxHookError> {
    let actual = crc32_ieee(bytes);
    if actual != expected_crc32 {
        return Err(OnnxHookError::ChecksumMismatch {
            expected: expected_crc32,
            actual,
        });
    }
    Ok(actual)
}

/// Lifecycle hook contract around an inference session.
pub trait OnnxRuntimeHook {
    fn pre_run(&self, input: &[f64], shape: &[usize]) -> Result<Vec<f64>, OnnxHookError>;
    fn post_run(&self, output: &[f64], shape: &[usize]) -> Result<Vec<f64>, OnnxHookError>;
}

/// Pre-inference guard validating shape, finiteness, and optional tightened box bounds.
#[derive(Debug, Clone)]
pub struct PreInferenceGuard {
    pub expected_shape: Vec<usize>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub eps_fp: f64,
}

impl PreInferenceGuard {
    pub fn validate(&self, input: &[f64], shape: &[usize]) -> Result<Vec<f64>, OnnxHookError> {
        let expected_elems: usize = self.expected_shape.iter().copied().product();
        let got_elems: usize = shape.iter().copied().product();
        if shape != self.expected_shape.as_slice() || input.len() != expected_elems || got_elems != input.len() {
            return Err(OnnxHookError::ShapeMismatch {
                expected: expected_elems,
                got: input.len(),
            });
        }
        if self.lower.len() != expected_elems || self.upper.len() != expected_elems || !self.eps_fp.is_finite() || self.eps_fp < 0.0 {
            return Err(OnnxHookError::InvalidBounds(0));
        }
        let mut out = Vec::with_capacity(input.len());
        for (i, &val) in input.iter().enumerate() {
            if !val.is_finite() {
                return Err(OnnxHookError::NonFiniteInput(i));
            }
            let lo = self.lower[i] + self.eps_fp;
            let hi = self.upper[i] - self.eps_fp;
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(OnnxHookError::InvalidBounds(i));
            }
            out.push(val.clamp(lo, hi));
        }
        Ok(out)
    }
}

/// Post-inference guard applying tightened safe projection into `[l_i + eps_fp, u_i - eps_fp]`.
#[derive(Debug, Clone)]
pub struct PostInferenceGuard {
    pub expected_shape: Vec<usize>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub eps_fp: f64,
}

impl PostInferenceGuard {
    pub fn project_safe(&self, output: &[f64], shape: &[usize]) -> Result<Vec<f64>, OnnxHookError> {
        let expected_elems: usize = self.expected_shape.iter().copied().product();
        let got_elems: usize = shape.iter().copied().product();
        if shape != self.expected_shape.as_slice() || output.len() != expected_elems || got_elems != output.len() {
            return Err(OnnxHookError::ShapeMismatch {
                expected: expected_elems,
                got: output.len(),
            });
        }
        if self.lower.len() != expected_elems || self.upper.len() != expected_elems || !self.eps_fp.is_finite() || self.eps_fp < 0.0 {
            return Err(OnnxHookError::InvalidBounds(0));
        }
        let mut clamped = Vec::with_capacity(output.len());
        for (i, &val) in output.iter().enumerate() {
            if !val.is_finite() {
                return Err(OnnxHookError::NonFiniteOutput(i));
            }
            let lo = self.lower[i] + self.eps_fp;
            let hi = self.upper[i] - self.eps_fp;
            if !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(OnnxHookError::InvalidBounds(i));
            }
            clamped.push(val.clamp(lo, hi));
        }
        Ok(clamped)
    }
}

/// Combined pre/post guard implementing `OnnxRuntimeHook`.
#[derive(Debug, Clone)]
pub struct GuardedPipelineHook {
    pub pre: PreInferenceGuard,
    pub post: PostInferenceGuard,
}

impl OnnxRuntimeHook for GuardedPipelineHook {
    fn pre_run(&self, input: &[f64], shape: &[usize]) -> Result<Vec<f64>, OnnxHookError> {
        self.pre.validate(input, shape)
    }

    fn post_run(&self, output: &[f64], shape: &[usize]) -> Result<Vec<f64>, OnnxHookError> {
        self.post.project_safe(output, shape)
    }
}

/// Execute full lifecycle: `verify -> pre_run -> session -> post_run / safe_clamp`.
pub fn run_guarded_lifecycle<H, S>(
    model_bytes: &[u8],
    expected_crc32: u32,
    hook: &H,
    input: &[f64],
    input_shape: &[usize],
    output_shape: &[usize],
    session_fn: S,
) -> Result<Vec<f64>, OnnxHookError>
where
    H: OnnxRuntimeHook,
    S: FnOnce(&[f64]) -> Result<Vec<f64>, OnnxHookError>,
{
    verify_onnx_checksum(model_bytes, expected_crc32)?;
    let safe_in = hook.pre_run(input, input_shape)?;
    let raw_out = session_fn(&safe_in)?;
    hook.post_run(&raw_out, output_shape)
}

/// Optional adapter marker enabled via `--features ort` (ONNX Runtime CPU/Zero-CUDA target).
#[cfg(feature = "ort")]
#[derive(Debug, Default, Clone, Copy)]
pub struct OrtSessionAdapter;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hook() -> GuardedPipelineHook {
        GuardedPipelineHook {
            pre: PreInferenceGuard {
                expected_shape: vec![1, 3],
                lower: vec![-1.0, -1.0, -1.0],
                upper: vec![1.0, 1.0, 1.0],
                eps_fp: 1e-6,
            },
            post: PostInferenceGuard {
                expected_shape: vec![1, 2],
                lower: vec![0.0, -5.0],
                upper: vec![10.0, 5.0],
                eps_fp: 1e-3,
            },
        }
    }

    #[test]
    fn checksum_verification_is_fail_closed() {
        let model = b"mock-onnx-payload-seed42";
        let crc = crc32_ieee(model);
        assert_eq!(verify_onnx_checksum(model, crc), Ok(crc));
        assert_eq!(
            verify_onnx_checksum(model, crc ^ 1),
            Err(OnnxHookError::ChecksumMismatch {
                expected: crc ^ 1,
                actual: crc
            })
        );
    }

    #[test]
    fn rejects_nan_inf_and_shape_mismatch() {
        let hook = sample_hook();
        assert_eq!(
            hook.pre_run(&[0.0, f64::NAN, 0.0], &[1, 3]),
            Err(OnnxHookError::NonFiniteInput(1))
        );
        assert_eq!(
            hook.pre_run(&[0.0, f64::INFINITY, 0.0], &[1, 3]),
            Err(OnnxHookError::NonFiniteInput(1))
        );
        assert_eq!(
            hook.pre_run(&[0.0, 0.0], &[1, 2]),
            Err(OnnxHookError::ShapeMismatch { expected: 3, got: 2 })
        );
        assert_eq!(
            hook.post_run(&[f64::NEG_INFINITY, 0.0], &[1, 2]),
            Err(OnnxHookError::NonFiniteOutput(0))
        );
    }

    #[test]
    fn applies_tightened_safe_projection_and_full_lifecycle() {
        let hook = sample_hook();
        let model = b"verified-onnx-bytes";
        let crc = crc32_ieee(model);

        let out = run_guarded_lifecycle(
            model,
            crc,
            &hook,
            &[-2.0, 0.5, 2.0],
            &[1, 3],
            &[1, 2],
            |safe_in| {
                // Verify pre-clamp respected tightened box [-1+1e-6, 1-1e-6]
                assert!((safe_in[0] - (-1.0 + 1e-6)).abs() < 1e-12);
                assert!((safe_in[2] - (1.0 - 1e-6)).abs() < 1e-12);
                Ok(vec![-3.0, 9.0]) // deliberately outside post bounds
            },
        )
        .expect("lifecycle should succeed");

        assert!((out[0] - 1e-3).abs() < 1e-12);
        assert!((out[1] - (5.0 - 1e-3)).abs() < 1e-12);

        let bad_bounds = PostInferenceGuard {
            expected_shape: vec![1],
            lower: vec![1.0],
            upper: vec![1.0],
            eps_fp: 0.1,
        };
        assert_eq!(
            bad_bounds.project_safe(&[1.0], &[1]),
            Err(OnnxHookError::InvalidBounds(0))
        );
    }
}
