# `icso-burn-backend` Design (Zero-CUDA)

Dual License: `MIT OR Apache-2.0` | `SEED = 42`

## 1. Architecture & Weight Bridge
`icso-burn-backend` defines the pure-Rust tensor loading contract connecting Python exports (`icso-dl/export.py` -> `manifest.json` + `.npz` / 32-byte aligned `.icso`) to Burn-compatible Rust backends without pulling CUDA, OpenBLAS, or heavy registry dependencies during default builds.

1. **Header & Integrity Verification:** Delegates directly to `icso-micro-nn` (`#![no_std]`, zero dependencies) to check magic `ICSO`, 32-byte header, 8-byte payload alignment, and IEEE 802.3 CRC32 (`0xEDB88320`).
2. **Shape & Finiteness Validation:** Verifies every requested tensor tag matches the caller-supplied shape and contains only finite values before constructing backend tensors.
3. **Backend Materialization:** Converts verified buffers through the `TensorBackend` trait (`ReferenceCpuBackend` in default builds).

## 2. Numerical Parity Tolerances
- **`f64` sections (`dtype_code = 2`):** `|rust - python| < 1e-12` (`PARITY_TOL_F64`)
- **`f32` sections (`dtype_code = 1`):** `|rust - python| < 1e-6` (`PARITY_TOL_F32`)

## 3. Feature Flags (Opt-In, Default = Off)
- `default = []` — Zero external dependencies beyond local `icso-micro-nn`.
- `burn-ndarray` — Opt-in adapter stub for Burn's pure-Rust CPU `ndarray` backend (Zero-CUDA).
- `burn-wgpu` (alias: `wgpu-backend`) — Opt-in adapter stub for portable WebGPU execution.
