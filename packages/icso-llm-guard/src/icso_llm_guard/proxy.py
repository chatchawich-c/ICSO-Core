"""OpenAI-compatible loopback reverse proxy with 4-gate pre/post hooks and redacted JSONL audit."""
from __future__ import annotations
import argparse, json, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from .gates import FourGateVerifier

SENSITIVE_KEYS = {"authorization", "api_key", "x-api-key", "token", "secret"}


def redact_dict(obj: dict[str, Any]) -> dict[str, Any]:
    return {k: ("[REDACTED]" if k.lower() in SENSITIVE_KEYS else v) for k, v in obj.items()}


def make_handler(upstream: str, verifier: FourGateVerifier, audit_path: Path | None, timeout_s: float = 10.0):
    class GuardProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _audit(self, event: dict[str, Any]) -> None:
            if audit_path is not None:
                audit_path.parent.mkdir(parents=True, exist_ok=True)
                with open(audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(redact_dict(event)) + "\n")

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "upstream": upstream})
                return
            if self.path == "/v1/models":
                try:
                    with urllib.request.urlopen(f"{upstream}/v1/models", timeout=timeout_s) as resp:
                        self._send_json(resp.status, json.loads(resp.read().decode("utf-8")))
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    self._send_json(502, {"error": "upstream_unavailable", "detail": str(exc)})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req_json = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "invalid_json"})
                return
            pre_dec = verifier.verify(req_json, raw_bytes=length)
            if not pre_dec.allowed:
                self._audit({"phase": "pre_request", "allowed": False, "blocked_gate": pre_dec.blocked_gate, "reasons": pre_dec.reasons})
                self._send_json(400, {"error": "blocked_by_4gate", "blocked_gate": pre_dec.blocked_gate, "reasons": pre_dec.reasons})
                return
            try:
                req = urllib.request.Request(f"{upstream}/v1/chat/completions", data=raw, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    resp_json = json.loads(resp.read().decode("utf-8"))
            except TimeoutError as exc:
                self._send_json(504, {"error": "upstream_timeout", "detail": str(exc)})
                return
            except (urllib.error.URLError, OSError) as exc:
                self._send_json(502, {"error": "upstream_unavailable", "detail": str(exc)})
                return

            post_dec = verifier.verify(resp_json if isinstance(resp_json, dict) else {})
            self._audit({"phase": "post_response", "allowed": post_dec.allowed, "blocked_gate": post_dec.blocked_gate, "backend_map": post_dec.backend_map})
            if not post_dec.allowed:
                self._send_json(422, {"error": "response_blocked_by_4gate", "blocked_gate": post_dec.blocked_gate, "reasons": post_dec.reasons})
                return
            self._send_json(200, post_dec.safe_payload)

    return GuardProxyHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="icso-llm-guard OpenAI-compatible loopback proxy")
    ap.add_argument("--upstream", default="http://127.0.0.1:8080")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--audit-log", default=None)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.upstream, FourGateVerifier(), Path(args.audit_log) if args.audit_log else None))
    srv.serve_forever()
