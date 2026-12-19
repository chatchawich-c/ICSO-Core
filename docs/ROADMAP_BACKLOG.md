# Consolidated Roadmap & Backlog — `ICSO-Core` & `*Core` Ecosystem

*(Snapshot of `[WIP]` and `[PLANNED]` items without fabricated metrics or DOIs.)*

## 1. `[WIP]` Items
- **`crates/icso-r` (R `extendr` CRAN package):**
  - `.Rd` docs (`man/icso-r.Rd`) & `tests/testthat` (`tests/testthat.R`, `tests/testthat/test-icso.R`)
  - `R_registerRoutines` / `src/Makevars` / `src/entrypoint.c` CRAN check polish
- **`crates/icso-plc-bridge` (`#![no_std]`, Zero-Heap):**
  - `ModbusTcpCodec` (45B ADU, FC `0x10`, `8 x f32` Big-Endian) & `ProfinetFrameCodec` (38B RT cyclic, `FrameID 0x8000..=0xBBFF`)
- **`crates/icso-core` (`#[cfg(feature = "cfd3d")]`):**
  - `cfd3d_hook` (`Cfd3dCouplingSpec::validate()`, `Cfd3dWakeBoundary`, `from_icso_setpoint()`)
- **`benchmarks/bench_baselines_q1.py`:**
  - Remaining datasets and uninstalled baselines (`SEED = 42`, Isolated Subprocess, Polars Zero-Pandas)

## 2. Advanced Compute & Operators (`[IMPLEMENTED]` Core Kernels + `[PLANNED]` Phase Diagram / Hardware Drivers)
- `[IMPLEMENTED]` `sem_pca_sheaf.rs`: Matrix-Free `GEMV` $O(n)$, `GEMM` $O(n^2)$, Exact Woodbury–SEM Inverse $O(n + (r+k)^3)$ (`W * W^{-1} = I` unit-tested), Randomized Residual Spectral Bound (`SEED = 42`)
- `[IMPLEMENTED]` `sheaf_monarch.rs`: $W_{\text{SM}} = P B_2 P^\top B_1 + L_{\mathcal{F}}$ (`O(n^{1.5})` GEMV, unit-tested)
- `[IMPLEMENTED]` `ab_strassen.rs`: Cache-Fused Alternative-Basis Strassen ($L \in \{1,2,3\}$ verified on $8 \times 8$ `SEED = 42` + IEEE-754 `f16` helpers)
- `[IMPLEMENTED]` `benchmarks/bench_roofline_io.py`: Isolated subprocess Roofline-IO comparison (`n = 64, 256, 1024` Dense vs ICSO Woodbury-SEM); full multi-$\beta$ phase diagram plotting remains `[PLANNED]`
- `[PLANNED]` `VendorHardwareDriver` (`icso-plc-bridge`): Siemens SIMATIC Industrial Edge, Rockwell FactoryTalk AI, Schneider EcoStruxure Edge AI

## 3. `[PLANNED]` Remaining Baselines & Datasets
- **Baselines:** `ngboost`, `vanilla_transformer`, `patchtst`, `tft`
- **Datasets:**
  - `CARE to Compare` (`10.5281/zenodo.10958774` / `10.5281/zenodo.15846963`)
  - `La Haute Borne SCADA` (`10.17632/vmyg4yp3s8.2`)
  - `SMARTEOLE Wake Steering` (`10.5281/zenodo.7342466`)
  - `customer_features` (`10.17632/krt74v58kt.1`)
  - `CAIR-CVD-2025` (`10.17632/d9scg7j8fp.1`)
  - `EcoIrrigate` (`10.17632/8x4v7yy3ds.1`)
  - `Extended IMF WEO` / `Samen Meten Wildfire` (`10.1007/s11869-023-01493-z`)
  - `Survey & Logistics Triads`
  - `Southern Thailand 14 TMD Stations (2013–2022)`

## 4. `[PLANNED]` Release, Q1 Paper & Ecosystem Integration
- Tag/Release `CoreHub` / `ICSO-Core` and switch 4 Spoke Repos (`StromaCore`, `InvariaCore`, `AetioCore`, `AnemoCore`) to `git` + `tag` + `default-features = false`; update `Q1_PAPER_OUTLINE.md` & `RELEASE_CHECKLIST.md` + `.docx`
- **Paper 23:** GGUF build on Colab, `mmap` binary in `paper23_dual_brain_copilot_live.py`, Mac benchmarks, sync `Manuscript_Paper23_Final.docx`
- **Colab Pro Phase 4 & `local-research-agent/`:** REAP pruning + `llama-imatrix` + 128-Byte GGUF Repacker + `rag_laplacian` / `code_sandbox` / Async Commit-Rollback-Cite-Check
