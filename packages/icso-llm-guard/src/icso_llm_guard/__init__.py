"""icso-llm-guard: 4-Gate Verifier, OpenAI Reverse Proxy, MCP Interceptor, and Quant Drift Auditor."""

from .gates import FourGateVerifier, GateDecision
from .mcp_interceptor import MCPToolInterceptor
from .proxy import make_handler, redact_dict
from .quant_audit import audit_quant_drift

GATE_ORDER = (
    "1_rank_dag_modwt",
    "2_lyapunov_pontryagin_fk",
    "3_pi_cons_projection",
    "4_certified_log_e_process",
)
SUPPORTED_QUANT_PROFILES = ("Q4_K_M", "IQ4_XS")

__all__ = [
    "FourGateVerifier",
    "GATE_ORDER",
    "GateDecision",
    "MCPToolInterceptor",
    "SUPPORTED_QUANT_PROFILES",
    "audit_quant_drift",
    "make_handler",
    "redact_dict",
]
