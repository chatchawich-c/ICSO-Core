# icso-llm-guard (Scaffold — Zero-External-Runtime)

Architecture specification for Edge-Safe LLM Guardrails:
- **OpenAI-compat reverse proxy + MCP interceptor**
- **4-Gate Verifier:**
  1. Gate 1: Rank-DAG / MODWT structural & spectral screen (`aetiocore_sem` / `anemocore`)
  2. Gate 2: Lyapunov / Pontryagin / FK-network margin check (`icso` Lyapunov-Margin / Thermal-Budget-CBF / FK-Thermal-Guard)
  3. Gate 3: Tightened Safe Projection `Pi_cons` (`icso` Certified-eProcess)
  4. Gate 4: Anytime-valid `CertifiedLogEProcess` monitor (`icso` Certified-eProcess)
- **Offline Quantization Drift Auditor:** Evaluates `Q4_K_M` / `IQ4_XS` logit/action drift against `fp16`/`fp32` reference.

> **PyPI Distribution:** Version `0.1.0`, published separately from `icso` (`pip install icso-llm-guard`).
