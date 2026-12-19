# `icso-onnx-hook` Design (Zero-CUDA)

Dual License: `MIT OR Apache-2.0` | `SEED = 42`

## 1. Inference Lifecycle Hook
Every ONNX Runtime execution passes through a deterministic fail-closed lifecycle:

`load -> verify -> pre_run -> session -> post_run -> safe_clamp`

1. **`load` / `verify`:** `verify_onnx_checksum` computes the pure-Rust IEEE 802.3 CRC32 (via `icso-micro-nn`) and refuses to invoke the session on mismatch.
2. **`pre_run`:** `PreInferenceGuard` verifies input shape, rejects `NaN`/`Inf`, and clamps values into the tightened feasible box $[l_i + \varepsilon_{\text{fp}}, u_i - \varepsilon_{\text{fp}}]$.
3. **`session`:** Executes the caller-provided inference closure (or optional `ort` session when `--features ort` is enabled).
4. **`post_run` / `safe_clamp`:** `PostInferenceGuard` verifies output shape, rejects `NaN`/`Inf`, and applies tightened safe projection $\Pi_{\text{cons}}$ into $[l_i + \varepsilon_{\text{fp}}, u_i - \varepsilon_{\text{fp}}]$.

## 2. Feature Flags (Opt-In, Default = Off)
- `default = []` — Zero external dependencies beyond local `icso-micro-nn`; no ONNX Runtime binary downloads on `cargo check`.
- `ort` (alias: `ort-hook`) — Opt-in adapter stub for integrating the `ort` crate on CPU/Zero-CUDA deployments.
