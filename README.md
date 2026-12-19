# ICSO-Core — Invariant Causal Sheaf-Operator Compute Library

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25149707.svg)](https://doi.org/10.5281/zenodo.25149707)

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://chatchawich-c.github.io/ICSO-Core/)
[![CoreHub](https://img.shields.io/badge/ecosystem-CoreHub%20Portal-indigo)](https://chatchawich-c.github.io/CoreHub/)
[![Rust](https://img.shields.io/badge/rust-%23!%5Bno__std%5D%20Pure%20Rust-orange)](https://github.com/chatchawich-c/ICSO-Core)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg)](https://github.com/chatchawich-c/ICSO-Core)

Pure-Rust (`#![no_std]` core crates, zero C/FORTRAN BLAS, Zero-Heap hot paths, Dual License `MIT OR Apache-2.0`, `SEED = 42`) compute library with Python (`PyO3`/`maturin` `< 5 MiB`, GIL-released, Zero-Copy `NumPy float32`/Polars), R (`extendr` CRAN-ready), and Industrial PLC Edge AI bridge under EU Erasmus+ CBHE **ECO-WIND** (Grant No. `ERASMUS-EDU-2025-CBHE-101177220`).

## Documentation

- **Central Ecosystem Portal (`CoreHub`):** [https://chatchawich-c.github.io/CoreHub/](https://chatchawich-c.github.io/CoreHub/)
- **`ICSO-Core` Documentation Site:** [https://chatchawich-c.github.io/ICSO-Core/](https://chatchawich-c.github.io/ICSO-Core/)
- **Workspace Docs (`.md` & `.docx`):**
  - [Docs Landing Page](docs/index.md)
  - [Q1 Paper Outline](docs/Q1_PAPER_OUTLINE.md) ([`.docx`](docs/Q1_PAPER_OUTLINE.docx))
  - [Roadmap & Backlog](docs/ROADMAP_BACKLOG.md) ([`.docx`](docs/ROADMAP_BACKLOG.docx))
  - [Release & Verification Checklist](docs/RELEASE_CHECKLIST.md) ([`.docx`](docs/RELEASE_CHECKLIST.docx))
  - [Ecosystem Action Plan](docs/ECOSYSTEM_ACTION_PLAN.md) ([`.docx`](docs/ECOSYSTEM_ACTION_PLAN.docx))

## PyPI Packages & Installation

```bash
# Core Rust-backed closed-loop engine (imports as `icso`)
pip install icso-core

# Companion Layer-3 extension packages (published independently on PyPI)
pip install icso-model-spec icso-ml icso-dl icso-llm-guard
```

| PyPI Package | Python Import | Version | Role | Compute Mode |
| :--- | :--- | :---: | :--- | :--- |
| **`icso-core`** | `import icso` | `0.1.4` | Core `#![no_std]` Rust operator, stats, PLC guard, and PyO3 bindings | Pure Rust / Zero-CUDA |
| **`icso-model-spec`** | `import icso_model_spec` | `0.1.0` | Interchange manifest (`manifest.json` + `.npz`) & 32B `.icso` CRC32 edge binary codec | Pure Python + NumPy / Zero-CUDA |
| **`icso-ml`** | `import icso_ml` | `0.1.0` | Layer-3 ML objectives (`Circular-Tobit`, `Born-Hermite`), survival, streaming alarms & `*Core` bridge | Zero-CUDA (`xgb`/`lgb`/`cat` optional) |
| **`icso-dl`** | `import icso_dl` | `0.1.0` | Physics-informed blocks (`AVF-PH-Sheaf`, `Sheaf-Curvature`, `Lindblad`, `Tropical-Arrhenius`, `E-LoRA`) | Pure NumPy default (`torch` optional extra) |
| **`icso-llm-guard`** | `import icso_llm_guard` | `0.1.0` | 4-Gate runtime verifier, OpenAI reverse proxy, MCP interceptor & quantization drift auditor | Zero-CUDA (`core` optional extra) |

## Implementation Status Matrix

| Component | Crate / Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| Core `#![no_std]` primitives, `RingBuffer`, `MatrixView`, `DeterministicRng` | `crates/icso-core` | `[IMPLEMENTED]` | Zero-Heap, `SEED = 42`, optional `cfd3d` feature gate |
| 5-Stage Operator ($\mathcal{L}_{\text{spec}}, \mathcal{S}_{\text{sch}}, \mathcal{G}_{\text{SPS}}, \mathcal{C}_{\text{ACI}}, \Pi_{\text{cons}}$) | `crates/icso-op` | `[IMPLEMENTED]` | Pure Rust `#![no_std]`, Sturm OD-SCSA, Woodbury-SEM Cholesky, FP Spectral Gap, Box-Simplex projection |
| Advanced Compute Kernels (`sem_pca_sheaf`, `sheaf_monarch`, `ab_strassen`) | `crates/icso-op` | `[IMPLEMENTED]` | Matrix-Free GEMV/GEMM, $W_{\text{SM}}$, Strassen $L \in \{1,2,3\}$ + `f16` helpers |
| Nonparametric Stats & Q1 Eval Suite ($\xi_n/T_n$, Rank $e$-Process, Theil-Sen, Spatial Median, $A^2_{\text{PW}}$) | `crates/icso-stats` | `[IMPLEMENTED]` | `#![no_std]` Zero-Heap hot paths + theorem-verifying unit tests |
| Python Bindings (`PyO3` `abi3-py39`, GIL-released) + `ICSOOperator` | `crates/icso-py`, `python/icso/` | `[IMPLEMENTED]` | Zero-Copy `float32`/Polars, no `pandas`, Wheel `0.218 MiB < 5 MiB` |
| R Bindings (`extendr` CRAN-ready) | `crates/icso-r`, `R/`, `man/`, `tests/` | `[IMPLEMENTED]` | `R CMD check --as-cran --no-manual`: `0 ERRORs, 0 WARNINGs, 3 NOTEs` |
| Benchmarks (`bench_icso.py`, `bench_roofline_io.py`, `bench_baselines_q1.py`) | `benchmarks/` | `[IMPLEMENTED]` / `[WIP]` | `SEED = 42`, `Peak RSS <= 150.0 MiB`; remaining baselines `[PLANNED]` |
| On-Premise / Offline Closed-Loop PLC Simulator & Guard | `crates/icso-plc-bridge` | `[IMPLEMENTED]` | `PlcStreamSimulator`, `EdgeAiClosedLoopBridge` |
| Wire-level Binary/TCP Protocol Codecs (`ModbusTcpCodec`, `ProfinetFrameCodec`) | `crates/icso-plc-bridge` | `[WIP]` | `#![no_std]` 45B MBAP & 38B RT cyclic codecs + boundary tests |
| Live Vendor Hardware Drivers (Siemens Industrial Edge, Rockwell FactoryTalk AI, Schneider EcoStruxure) | `crates/icso-plc-bridge` | `[PLANNED]` | `VendorBridgeConfig` + `VendorHardwareDriver` descriptors |
