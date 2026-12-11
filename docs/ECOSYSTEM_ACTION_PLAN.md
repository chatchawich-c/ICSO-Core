# `[PLANNED]` Ecosystem Integration Action Plan (`Paper 23`, `Colab Phase 4`, `local-research-agent/`)

*(All items below are `[PLANNED]` and carry no fabricated benchmark numbers or DOIs.)*

## 1. Paper 23 — Dual-Brain Neuro-Symbolic Edge Copilot `[PLANNED]` (`[IMPLEMENTED_SCAFFOLD]` `mmap` loader)
- **GGUF Build on Colab:** Quantize and package edge model weights into GGUF format `[PLANNED]`.
- **`mmap` Binary Upgrade (`paper23_dual_brain_copilot_live.py`):** Zero-copy `mmap` binary loader (`ecosystem/paper23/mmap_copilot_loader_stub.py`) — smoke test passed (`PAPER23_MMAP_SMOKE_OK`).
- **Mac Benchmark & Manuscript Sync:** Measure real latency/RSS on MacBook Pro (`x86_64`, 8 GB RAM) and synchronize observed numbers across Abstract, Table 2, Table 3, Table 4, and Figure 3 in `Manuscript_Paper23_Final.docx` `[PLANNED]`.

## 2. Colab Pro Phase 4 — REAP + `llama-imatrix` + 128-Byte GGUF Repacker `[PLANNED]`
- **PROTOTYPE Mode (T4/L4):** `ecosystem/colab_phase4/reap_imatrix_repack.sh PROTOTYPE --dry-run` verified (`COLAB_PHASE4_DRY_RUN_OK`); live GPU execution `[PLANNED]`.
- **PRODUCTION Mode (G4 96 GB):** Scale to `Qwen3.8-Flash-Next-FP8` with deterministic calibration seeds and strict output verification `[PLANNED]`.

## 3. `local-research-agent/` Architecture `[PLANNED]` (`[IMPLEMENTED_SCAFFOLD]` core guards)
- **`rag_laplacian` & `code_sandbox`:** `ecosystem/local_research_agent/rag_laplacian.py` — smoke test passed (`RAG_LAPLACIAN_SANDBOX_SMOKE_OK`).
- **Async Commit / Rollback / Cite-Check:** `ecosystem/local_research_agent/tx_cite_check.py` — smoke test passed (`TX_CITE_CHECK_SMOKE_OK`).
