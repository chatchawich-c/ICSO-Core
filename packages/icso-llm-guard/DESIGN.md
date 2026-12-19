# `icso-llm-guard` Design Specification (`MIT OR Apache-2.0`)

## 1. Architecture Flow (Fail-Closed, Zero-Heavy-Dependency)
```text
Client / Agent
  ├──► OpenAI Reverse Proxy (`proxy.py`, `127.0.0.1`) ──► Upstream `llama-server` (`127.0.0.1:8080`)
  └──► MCP JSON-RPC 2.0 Interceptor (`mcp_interceptor.py`)
          │
          ▼
  4-Gate Runtime Verifier (`gates.py`)
    ├─ Gate 1: Input Anomaly & Causality (`NaN`/`Inf`, payload limit, MODWT / Rank-DAG)
    ├─ Gate 2: Stability & Thermal Margin (`lyapunov_margin`, `pontryagin_shadow_derate`, `fk_network_margin`)
    ├─ Gate 3: Tightened Safe Projection `Pi_cons` (`eps_fp`-compensated clamp)
    └─ Gate 4: Anytime Certified Alarm (`RankEProcessGuard`, alpha=0.05)
          │
          ▼
  Redacted Audit Log (JSONL) & Offline Quantization Drift Auditor (`quant_audit.py`: `Q4_K_M` / `IQ4_XS`)
```

## 2. Backend Transparency & Security Limitations
- Every `GateDecision` reports `backend_map` explicitly distinguishing `"rust_wheel"` (`anemocore`, `aetiocore_sem`, `icso`) from `"python_fallback"`.
- **Scope Limitations:** `icso-llm-guard` provides runtime numerical/structural verification and local loopback proxying (`127.0.0.1`); it does **not** replace TLS termination, OAuth/JWT edge authentication, or OS-level container sandboxing.
