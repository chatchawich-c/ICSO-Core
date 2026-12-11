# `[PLANNED]` Release & Verification Checklist — `icso-core` (`v0.1.0`)

## 1. Rust Core & `#![no_std]` Gates
- [x] `cargo test --workspace --features icso-core/cfd3d` passes all unit tests (`18 passed`, `[IMPLEMENTED]`).
- [x] `cargo check --no-default-features -p icso-core -p icso-op -p icso-stats -p icso-plc-bridge` passes (`[IMPLEMENTED]`).
- [x] `cargo clippy --workspace --all-targets -- -D warnings` passes with zero warnings (`[IMPLEMENTED]`).
- [x] `cargo fmt --all -- --check` passes cleanly (`[IMPLEMENTED]`).

## 2. Python (`PyO3`/`maturin`) & Memory Gates
- [x] `maturin build --release --strip` produces `.whl` `< 5 MiB` (observed: `0.218 MiB`, `[IMPLEMENTED]`).
- [x] Isolated subprocess benchmark (`SEED = 42`) confirms `Peak RSS <= 150.0 MiB` (observed: `25.02 MiB` / `26.125 MiB`, `[IMPLEMENTED]`).
- [x] Zero `pandas` in compute path (`NumPy float32` + `Polars` only).

## 3. R (`extendr`) CRAN Readiness `[IMPLEMENTED - NO_MANUAL]`
- [x] Installed `testthat` in R 4.5.0 (`checking package dependencies ... OK`).
- [x] Wired `src/Makevars`, `src/entrypoint.c`, and `[workspace]` in `crates/icso-r/Cargo.toml`; `R CMD INSTALL` and `R CMD check --as-cran` compilation/loading pass (PDF manual check requires `pdflatex` on host).

## 4. Q1 Baseline & Ablation Benchmark Population `[WIP]`
- [x] Executed `benchmarks/bench_baselines_q1.py` with `polars` on `RED-BASIS-2026` (6 ablations + `icso`, `xgboost`, `lightgbm`) and `Cleaned SCADA (edp.csv)` (`icso`, `xgboost`, `lightgbm`).
- [ ] Install `catboost`, `ngboost`, `torch` (`vanilla_transformer`, `patchtst`, `tft`) and run `care_to_compare` to complete remaining `[PLANNED]` rows.
- [x] Populated observed metrics into `docs/Q1_PAPER_OUTLINE.md` and exported `docs/Q1_PAPER_OUTLINE.docx`.
