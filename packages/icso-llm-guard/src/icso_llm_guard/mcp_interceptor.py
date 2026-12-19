"""MCP JSON-RPC 2.0 Tool Interceptor (Fail-Closed with -32001 error on policy/gate violation)."""
from __future__ import annotations
import math
from typing import Any
from .gates import FourGateVerifier


class MCPToolInterceptor:
    """Validates MCP tools/call requests against allowlist, path safety, and Gates 2-4."""

    def __init__(
        self,
        allowlist: dict[str, tuple[float, float]] | None = None,
        verifier: FourGateVerifier | None = None,
    ) -> None:
        self.allowlist = allowlist or {"set_derate_limit": (0.0, 1.0), "read_scada_summary": (0.0, 1000.0)}
        self.verifier = verifier or FourGateVerifier()

    def intercept(self, rpc_req: dict[str, Any]) -> dict[str, Any]:
        req_id = rpc_req.get("id")
        if rpc_req.get("method") != "tools/call":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"status": "passthrough"}}

        params = rpc_req.get("params", {})
        tool_name = params.get("name", "")
        args = params.get("arguments", {})

        def _err(gate: str, reasons: list[str]) -> dict[str, Any]:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32001, "message": "MCP tool call blocked", "data": {"blocked_gate": gate, "reasons": reasons}},
            }

        if tool_name not in self.allowlist:
            return _err("mcp_allowlist", [f"unknown tool: {tool_name}"])

        lo, hi = self.allowlist[tool_name]
        for k, v in args.items():
            if isinstance(v, str) and (".." in v or v.startswith("/")):
                return _err("mcp_path_guard", [f"path traversal/absolute path rejected in {k}"])
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if not math.isfinite(fv) or fv < lo or fv > hi:
                    return _err("mcp_range_guard", [f"argument {k}={v} outside [{lo}, {hi}]"])

        dec = self.verifier.verify(args if isinstance(args, dict) else {})
        if not dec.allowed:
            return _err(dec.blocked_gate or "4_gate_verifier", dec.reasons)

        return {"jsonrpc": "2.0", "id": req_id, "result": {"allowed": True, "safe_arguments": dec.safe_payload, "backend_map": dec.backend_map}}
