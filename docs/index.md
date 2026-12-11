# ICSO (`icso-core`) Documentation

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://chatchawich-c.github.io/icso-core/)
[![CoreHub](https://img.shields.io/badge/ecosystem-CoreHub%20Portal-indigo)](https://chatchawich-c.github.io/CoreHub/)
[![Rust](https://img.shields.io/badge/rust-%23!%5Bno__std%5D%20Pure%20Rust-orange)](https://github.com/chatchawich-c/icso-core)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green.svg)](https://github.com/chatchawich-c/icso-core)

**ICSO (`icso-core`)** is a Pure-Rust (`#![no_std]` core crates, zero C/FORTRAN BLAS, Zero-Heap hot paths, `SEED = 42`) Invariant Causal Sheaf-Operator compute library within the [`*Core` Ecosystem Hub](https://chatchawich-c.github.io/CoreHub/).

## 5-Stage Operator Architecture

1. **Stage 1 — $\mathcal{L}_{\text{spec}}$ (`od_scsa_decompose`):** 1D Semiclassical Schrödinger (OD-SCSA) spectral decomposition via Sturm sequence & Gershgorin bisection.
2. **Stage 2 — $\mathcal{S}_{\text{sch}}$ (`sheaf_schrodinger_step`):** Sheaf-Schrödinger diffusion with $L_1$-sheaf total variation and robust median edge discrepancy.
3. **Stage 3 — $\mathcal{G}_{\text{SPS}}$ (`sem_pca_sheaf`, `sheaf_monarch`, `ab_strassen`):** Matrix-Free SEM–PCA–Sheaf (`O(n)` GEMV, Woodbury-SEM Cholesky inverse), Sheaf-Monarch, and cache-fused Strassen ($L \in \{1, 2, 3\}$).
4. **Stage 4 — $\mathcal{C}_{\text{ACI}}$ (`OnlineAci`, `RankEProcess`, `fp_spectral_gap`):** Born-Weibull tail density, Online Adaptive Conformal Inference, anytime-valid Rank $e$-Process, and Fokker-Planck spectral gap.
5. **Stage 5 — $\Pi_{\text{cons}}$ (`project_conservation`):** Exact box-simplex conservation projection in-place.

## Crates & Language Bindings

- **Core `#![no_std]` Crates:** `crates/icso-core`, `crates/icso-op`, `crates/icso-stats`, `crates/icso-plc-bridge`
- **Python (`PyO3`/`maturin`):** `crates/icso-py`, `python/icso/` — `cp39-abi3` wheel (`0.218 MiB < 5 MiB`), GIL-released, Zero-Copy `NumPy float32` & Polars (zero `pandas`)
- **R (`extendr`):** `crates/icso-r`, `R/`, `man/`, `tests/` — CRAN-checked (`0 ERRORs, 0 WARNINGs`)

## Project Documents

- [Q1 Paper Outline](Q1_PAPER_OUTLINE.md)
- [Roadmap & Backlog](ROADMAP_BACKLOG.md)
- [Release & Verification Checklist](RELEASE_CHECKLIST.md)
- [Ecosystem Action Plan](ECOSYSTEM_ACTION_PLAN.md)
- [Back to CoreHub Portal](https://chatchawich-c.github.io/CoreHub/)
