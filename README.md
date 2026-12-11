# ICSO (`icso-core`) — Invariant Causal Sheaf-Operator Compute Library

Pure-Rust (`#![no_std]` core crates, zero C/FORTRAN BLAS, Zero-Heap hot paths, Dual License `MIT OR Apache-2.0`, `SEED = 42`) compute library with Python (`PyO3`/`maturin` `< 5 MiB`, GIL-released, Zero-Copy `NumPy float32`/Polars), R (`extendr` CRAN-ready), and Industrial PLC Edge AI bridge.

## Implementation Status Matrix

| Component | Crate / Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| Core `#![no_std]` primitives, `RingBuffer`, `MatrixView`, `DeterministicRng` | `crates/icso-core` | `[IMPLEMENTED]` | Zero-Heap, `SEED = 42`, optional `cfd3d` feature gate |
| 5-Stage Operator ($\mathcal{L}_{\text{spec}}, \mathcal{S}_{\text{sch}}, \mathcal{G}_{\text{SPS}}, \mathcal{C}_{\text{ACI}}, \Pi_{\text{cons}}$) | `crates/icso-op` | `[IMPLEMENTED]` | Pure Rust `#![no_std]`, Sturm OD-SCSA, Woodbury-SEM Cholesky, FP Spectral Gap, Box-Simplex projection |
| Nonparametric Stats & Q1 Eval Suite ($\xi_n/T_n$, Rank $e$-Process, Theil-Sen, Spatial Median, $A^2_{\text{PW}}$) | `crates/icso-stats` | `[IMPLEMENTED]` | `#![no_std]` Zero-Heap hot paths + theorem-verifying unit tests |
| Python Bindings (`PyO3` `abi3-py39`, GIL-released) + `ICSOOperator` | `crates/icso-py`, `python/icso/` | `[IMPLEMENTED]` | Zero-Copy `float32`/Polars, no `pandas` |
| R Bindings (`extendr` CRAN-ready) | `crates/icso-r`, `R/`, `DESCRIPTION`, `NAMESPACE` | `[IMPLEMENTED]` | Standalone CRAN package layout |
| Isolated Subprocess Benchmark (`SEED = 42`, `RSS <= 150 MiB`, Wheel `< 5 MiB`) | `benchmarks/bench_icso.py` | `[IMPLEMENTED]` | Separates warm-up from `p50`/`p99` |
| On-Premise / Offline Closed-Loop PLC Simulator & Guard | `crates/icso-plc-bridge` | `[IMPLEMENTED]` | `PlcStreamSimulator`, `EdgeAiClosedLoopBridge` |
| Wire-level Binary/TCP Protocol Codecs (`ModbusTcpCodec`, `ProfinetFrameCodec`) | `crates/icso-plc-bridge` | `[WIP]` | Framing stubs for TCP/RT payloads |
| Live Vendor Hardware Drivers (Siemens Industrial Edge, Rockwell FactoryTalk AI, Schneider EcoStruxure) | `crates/icso-plc-bridge` | `[PLANNED]` | Vendor SDK / live gRPC / CIP adapters |
