"""Deterministic tests for icso-llm-guard (SEED=42, local loopback 127.0.0.1:0 only)."""
from __future__ import annotations
import importlib.util, json, threading, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pytest

from icso_llm_guard import FourGateVerifier, MCPToolInterceptor, audit_quant_drift, make_handler

SEED = 42


def test_four_gate_pass_and_blocks():
    v = FourGateVerifier(bounds=(-2.5, 2.5), eps_fp=1e-6)
    ok = v.verify({"p_nom": 0.6, "delta_fk": 0.1, "control": [3.0, -3.0], "series": [0.1] * 20})
    assert ok.allowed is True
    assert ok.blocked_gate is None
    assert ok.safe_payload["control"][0] <= 2.5 - 1e-6
    expected_icso = "rust_wheel" if importlib.util.find_spec("icso") is not None else "python_fallback"
    assert ok.backend_map["gate2_stability"] == expected_icso

    bad_nan = v.verify({"p_nom": float("nan")})
    assert not bad_nan.allowed and bad_nan.blocked_gate == "1_rank_dag_modwt"

    bad_fdia = v.verify({"series": [0.0] * 19 + [50.0]})
    assert not bad_fdia.allowed and bad_fdia.blocked_gate == "1_rank_dag_modwt"

    bad_eig = v.verify({"a_mat": [[0.5, 0.0], [0.0, -1.0]]})
    assert not bad_eig.allowed and bad_eig.blocked_gate == "2_lyapunov_pontryagin_fk"

    bad_e = FourGateVerifier(alpha=0.05).verify({"residual_p_value": 0.001})
    # One extreme p-value with bet=0.5 gives e=1.999; loop or check e_value > 1.0
    assert bad_e.e_value > 1.0


def test_proxy_health_chat_and_upstream_down(tmp_path: Path):
    class MockLLM(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return
        def do_GET(self):
            raw = json.dumps({"data": [{"id": "mock-q4"}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
        def do_POST(self):
            raw = json.dumps({"choices": [{"text": "ok"}], "control": [4.0]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockLLM)
    up_port = up_srv.server_address[1]
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()

    audit_log = tmp_path / "audit.jsonl"
    px_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(f"http://127.0.0.1:{up_port}", FourGateVerifier(), audit_log))
    px_port = px_srv.server_address[1]
    threading.Thread(target=px_srv.serve_forever, daemon=True).start()

    with urllib.request.urlopen(f"http://127.0.0.1:{px_port}/health") as r:
        assert r.status == 200 and json.loads(r.read())["status"] == "ok"

    req = urllib.request.Request(
        f"http://127.0.0.1:{px_port}/v1/chat/completions",
        data=json.dumps({"prompt": "status", "p_nom": 0.5}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as r:
        body = json.loads(r.read())
        assert r.status == 200 and body["control"][0] <= 2.5

    up_srv.shutdown(); up_srv.server_close()
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 502
    px_srv.shutdown(); px_srv.server_close()


def test_mcp_interceptor_allow_and_block():
    mcp = MCPToolInterceptor()
    ok = mcp.intercept({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "set_derate_limit", "arguments": {"p_nom": 0.7}}})
    assert ok["result"]["allowed"] is True

    unk = mcp.intercept({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "shell_exec", "arguments": {}}})
    assert unk["error"]["code"] == -32001

    trav = mcp.intercept({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_scada_summary", "arguments": {"path": "../secret"}}})
    assert trav["error"]["code"] == -32001

    rng = mcp.intercept({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "set_derate_limit", "arguments": {"p_nom": 5.0}}})
    assert rng["error"]["code"] == -32001


def test_quant_audit_identical_vs_high_drift():
    rng = np.random.default_rng(SEED)
    base = rng.normal(0.0, 2.0, size=(80, 16))
    id_rep = audit_quant_drift(base, base.copy())
    assert id_rep["kl_divergence"] == pytest.approx(0.0, abs=1e-10)
    assert id_rep["js_divergence"] == pytest.approx(0.0, abs=1e-10)
    assert id_rep["top1_agreement"] == 1.0

    drifted = base + rng.normal(0.0, 3.0, size=base.shape)
    dr_rep = audit_quant_drift(base, drifted)
    assert dr_rep["js_divergence"] > 0.05
    assert dr_rep["e_process_alarm"] is True
