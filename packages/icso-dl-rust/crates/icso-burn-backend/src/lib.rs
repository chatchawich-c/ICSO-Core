//! Zero-CUDA Burn backend contracts and verified `.icso` artifact loader.
//!
//! Uses `icso-micro-nn` (`#![no_std]`) to validate the 32-byte header,
//! 8-byte payload alignment, and IEEE 802.3 CRC32 before constructing tensors.

use icso_micro_nn::{parse_edge_header, parse_sections, read_section_f64, EdgeError, SectionMeta};

pub const BACKEND_STATUS: &str = "contract_zero_cuda";
pub const SEED: u64 = 42;
pub const PARITY_TOL_F64: f64 = 1e-12;
pub const PARITY_TOL_F32: f32 = 1e-6;

/// Dtype code conventions matching `.icso` edge binary spec.
pub const DTYPE_F32: u32 = 1;
pub const DTYPE_F64: u32 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BurnBackendError {
    Edge(EdgeError),
    ShapeMismatch {
        tag: [u8; 4],
        expected: usize,
        got: usize,
    },
    UnsupportedDtype(u32),
    SectionNotFound([u8; 4]),
    NonFiniteValue([u8; 4]),
    TooManySections(usize),
}

impl From<EdgeError> for BurnBackendError {
    fn from(e: EdgeError) -> Self {
        Self::Edge(e)
    }
}

/// Abstract tensor backend trait allowing pure-Rust CPU, `burn-ndarray`, or `burn-wgpu`.
pub trait TensorBackend {
    type Tensor;

    fn name(&self) -> &'static str;
    fn from_f64_slice(&self, data: &[f64], shape: &[usize]) -> Result<Self::Tensor, BurnBackendError>;
    fn from_f32_slice(&self, data: &[f32], shape: &[usize]) -> Result<Self::Tensor, BurnBackendError>;
    fn to_f64_vec(&self, tensor: &Self::Tensor) -> Vec<f64>;
}

/// Minimal pure-Rust dense tensor for Zero-BLAS reference execution and parity checks.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseHostTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

/// Zero-dependency reference CPU backend (no BLAS / no CUDA).
#[derive(Debug, Default, Clone, Copy)]
pub struct ReferenceCpuBackend;

impl TensorBackend for ReferenceCpuBackend {
    type Tensor = DenseHostTensor;

    fn name(&self) -> &'static str {
        "reference_cpu_zero_blas"
    }

    fn from_f64_slice(&self, data: &[f64], shape: &[usize]) -> Result<Self::Tensor, BurnBackendError> {
        let expected: usize = shape.iter().copied().product();
        if data.len() != expected {
            return Err(BurnBackendError::ShapeMismatch {
                tag: *b"HOST",
                expected,
                got: data.len(),
            });
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(BurnBackendError::NonFiniteValue(*b"HOST"));
        }
        Ok(DenseHostTensor {
            shape: shape.to_vec(),
            data: data.to_vec(),
        })
    }

    fn from_f32_slice(&self, data: &[f32], shape: &[usize]) -> Result<Self::Tensor, BurnBackendError> {
        let converted: Vec<f64> = data.iter().map(|&v| v as f64).collect();
        self.from_f64_slice(&converted, shape)
    }

    fn to_f64_vec(&self, tensor: &Self::Tensor) -> Vec<f64> {
        tensor.data.clone()
    }
}

/// Verified metadata descriptor for a single tensor section inside `.icso`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpec {
    pub tag: [u8; 4],
    pub dtype_code: u32,
    pub n_elems: u32,
    pub raw_bytes: u32,
    pub data_offset: usize,
}

/// Verified model specification extracted from an `.icso` edge binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IcsoBurnModelSpec {
    pub version: u16,
    pub flags_dtype: u16,
    pub model_kind: u32,
    pub crc32: u32,
    pub n_sections: u32,
    pub sections: Vec<TensorSpec>,
}

/// Verified model specification paired with backend-materialized tensors.
#[derive(Debug, Clone)]
pub struct LoadedArtifact<T> {
    pub spec: IcsoBurnModelSpec,
    pub tensors: Vec<([u8; 4], T)>,
}

fn read_section_f32(buf: &[u8], sec: &SectionMeta, dst: &mut [f32]) -> Result<usize, EdgeError> {
    let n = sec.n_elems as usize;
    if dst.len() < n || sec.data_offset + n * 4 > buf.len() {
        return Err(EdgeError::BufferTooSmall);
    }
    for (i, out) in dst.iter_mut().take(n).enumerate() {
        let s = sec.data_offset + i * 4;
        *out = f32::from_le_bytes([buf[s], buf[s + 1], buf[s + 2], buf[s + 3]]);
    }
    Ok(n)
}

/// Verify `.icso` 32B header, CRC32, 8-byte alignment, and load requested tensors into `backend`.
pub fn load_icso_artifact<B: TensorBackend>(
    buf: &[u8],
    expected_shapes: &[([u8; 4], &[usize])],
    backend: &B,
) -> Result<LoadedArtifact<B::Tensor>, BurnBackendError> {
    let hdr = parse_edge_header(buf)?;
    let n_sec = hdr.n_sections as usize;
    if n_sec > 256 {
        return Err(BurnBackendError::TooManySections(n_sec));
    }

    let mut raw_secs = vec![
        SectionMeta {
            tag: [0; 4],
            dtype_code: 0,
            n_elems: 0,
            raw_bytes: 0,
            data_offset: 0,
        };
        n_sec
    ];
    let parsed_n = parse_sections(buf, &mut raw_secs)?;
    raw_secs.truncate(parsed_n);

    let sections: Vec<TensorSpec> = raw_secs
        .iter()
        .map(|s| TensorSpec {
            tag: s.tag,
            dtype_code: s.dtype_code,
            n_elems: s.n_elems,
            raw_bytes: s.raw_bytes,
            data_offset: s.data_offset,
        })
        .collect();

    let mut tensors = Vec::with_capacity(expected_shapes.len());
    for &(tag, shape) in expected_shapes {
        let sec = raw_secs
            .iter()
            .find(|s| s.tag == tag)
            .ok_or(BurnBackendError::SectionNotFound(tag))?;
        let expected_elems: usize = shape.iter().copied().product();
        let got_elems = sec.n_elems as usize;
        if got_elems != expected_elems {
            return Err(BurnBackendError::ShapeMismatch {
                tag,
                expected: expected_elems,
                got: got_elems,
            });
        }
        let tensor = match sec.dtype_code {
            DTYPE_F64 => {
                let mut vals = vec![0.0f64; got_elems];
                read_section_f64(buf, sec, &mut vals)?;
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(BurnBackendError::NonFiniteValue(tag));
                }
                backend.from_f64_slice(&vals, shape)?
            }
            DTYPE_F32 => {
                let mut vals = vec![0.0f32; got_elems];
                read_section_f32(buf, sec, &mut vals)?;
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(BurnBackendError::NonFiniteValue(tag));
                }
                backend.from_f32_slice(&vals, shape)?
            }
            other => return Err(BurnBackendError::UnsupportedDtype(other)),
        };
        tensors.push((tag, tensor));
    }

    Ok(LoadedArtifact {
        spec: IcsoBurnModelSpec {
            version: hdr.version,
            flags_dtype: hdr.flags_dtype,
            model_kind: hdr.model_kind,
            crc32: hdr.crc32,
            n_sections: hdr.n_sections,
            sections,
        },
        tensors,
    })
}

/// Optional adapter marker enabled via `--features burn-ndarray` (Zero-CUDA CPU Burn target).
#[cfg(feature = "burn-ndarray")]
#[derive(Debug, Default, Clone, Copy)]
pub struct BurnNdarrayAdapter;

/// Optional adapter marker enabled via `--features burn-wgpu` (portable WebGPU Burn target).
#[cfg(feature = "burn-wgpu")]
#[derive(Debug, Default, Clone, Copy)]
pub struct BurnWgpuAdapter;

#[cfg(test)]
mod tests {
    use super::*;
    use icso_micro_nn::{crc32_ieee, EDGE_MAGIC};

    fn build_edge_bin(sections: &[([u8; 4], u32, &[u8])]) -> Vec<u8> {
        let mut payload = Vec::new();
        for &(tag, dtype, raw) in sections {
            let elem_size = if dtype == DTYPE_F32 { 4 } else { 8 };
            let n_elems = (raw.len() / elem_size) as u32;
            payload.extend_from_slice(&tag);
            payload.extend_from_slice(&dtype.to_le_bytes());
            payload.extend_from_slice(&n_elems.to_le_bytes());
            payload.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            payload.extend_from_slice(raw);
            let pad = (8 - (raw.len() % 8)) % 8;
            payload.extend(std::iter::repeat(0u8).take(pad));
        }
        let crc = crc32_ieee(&payload);
        let mut buf = Vec::with_capacity(32 + payload.len());
        buf.extend_from_slice(&EDGE_MAGIC);
        buf.extend_from_slice(&1u16.to_le_bytes()); // version
        buf.extend_from_slice(&2u16.to_le_bytes()); // flags_dtype
        buf.extend_from_slice(&7u32.to_le_bytes()); // model_kind
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // reserved
        buf.extend_from_slice(&payload);
        buf
    }

    #[test]
    fn loads_valid_f64_and_f32_with_parity() {
        let w_f64 = [0.25f64, -0.5, 0.75, 1.0];
        let mut w_raw = Vec::new();
        for v in w_f64 {
            w_raw.extend_from_slice(&v.to_le_bytes());
        }
        let b_f32 = [0.1f32, -0.2f32, 0.3f32];
        let mut b_raw = Vec::new();
        for v in b_f32 {
            b_raw.extend_from_slice(&v.to_le_bytes());
        }
        let bin = build_edge_bin(&[(*b"W001", DTYPE_F64, &w_raw), (*b"B001", DTYPE_F32, &b_raw)]);
        let backend = ReferenceCpuBackend;
        let loaded = load_icso_artifact(
            &bin,
            &[(*b"W001", &[2, 2]), (*b"B001", &[3])],
            &backend,
        )
        .expect("valid .icso artifact");

        assert_eq!(loaded.spec.version, 1);
        assert_eq!(loaded.spec.n_sections, 2);
        let got_w = backend.to_f64_vec(&loaded.tensors[0].1);
        for (a, b) in got_w.iter().zip(w_f64.iter()) {
            assert!((a - b).abs() < PARITY_TOL_F64);
        }
        let got_b = backend.to_f64_vec(&loaded.tensors[1].1);
        for (a, b) in got_b.iter().zip(b_f32.iter()) {
            assert!(((*a as f32) - *b).abs() < PARITY_TOL_F32);
        }
    }

    #[test]
    fn rejects_corrupt_crc_and_shape_mismatch() {
        let w_f64 = [1.0f64, 2.0, 3.0, 4.0];
        let mut w_raw = Vec::new();
        for v in w_f64 {
            w_raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut bin = build_edge_bin(&[(*b"W001", DTYPE_F64, &w_raw)]);
        let backend = ReferenceCpuBackend;

        let shape_err = load_icso_artifact(&bin, &[(*b"W001", &[2, 3])], &backend);
        assert_eq!(
            shape_err.unwrap_err(),
            BurnBackendError::ShapeMismatch {
                tag: *b"W001",
                expected: 6,
                got: 4
            }
        );

        let last = bin.len() - 1;
        bin[last] ^= 0xFF;
        let crc_err = load_icso_artifact(&bin, &[(*b"W001", &[2, 2])], &backend);
        assert_eq!(crc_err.unwrap_err(), BurnBackendError::Edge(EdgeError::CrcMismatch));
    }

    #[test]
    fn rejects_missing_section_and_unsupported_dtype() {
        let raw = [0u8; 8];
        let bin = build_edge_bin(&[(*b"X001", 99, &raw)]);
        let backend = ReferenceCpuBackend;
        assert_eq!(
            load_icso_artifact(&bin, &[(*b"NOPE", &[1])], &backend).unwrap_err(),
            BurnBackendError::SectionNotFound(*b"NOPE")
        );
        assert_eq!(
            load_icso_artifact(&bin, &[(*b"X001", &[1])], &backend).unwrap_err(),
            BurnBackendError::UnsupportedDtype(99)
        );
    }
}
