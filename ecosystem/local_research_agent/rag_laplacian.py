"""[IMPLEMENTED_SCAFFOLD] local-research-agent: Graph-Laplacian RAG scorer & isolated code_sandbox."""

from __future__ import annotations

import subprocess
import sys
import numpy as np


def rag_laplacian_score(
    query_sim: np.ndarray,
    adj_weights: np.ndarray,
    alpha: float = 0.25,
) -> np.ndarray:
    """Smooth retrieval scores over document graph via 1-step Laplacian diffusion."""
    q = np.asarray(query_sim, dtype=np.float32)
    w = np.asarray(adj_weights, dtype=np.float32)
    deg = np.sum(w, axis=1)
    lap_q = deg * q - (w @ q)
    return q - alpha * lap_q


def run_in_code_sandbox(code: str, timeout_s: int = 10) -> tuple[int, str, str]:
    """Execute verification snippet in an isolated Python subprocess."""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return proc.returncode, proc.stdout, proc.stderr


def smoke_test() -> None:
    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    w = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.5], [0.0, 0.5, 0.0]], dtype=np.float32)
    smoothed = rag_laplacian_score(q, w, alpha=0.25)
    assert smoothed[1] > 0.0 and smoothed[0] < 1.0
    rc, out, _ = run_in_code_sandbox("print('SANDBOX_OK')")
    assert rc == 0 and out.strip() == "SANDBOX_OK"
    print("RAG_LAPLACIAN_SANDBOX_SMOKE_OK")


if __name__ == "__main__":
    smoke_test()
