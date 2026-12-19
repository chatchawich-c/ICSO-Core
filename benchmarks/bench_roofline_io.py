#!/usr/bin/env python3
"""[WIP] Roofline-IO Benchmark Harness & Phase Diagram across Machine Balance beta = F/B.

Compares Dense O(n^3) solve vs ICSO Matrix-Free Woodbury-SEM O(n k^2 + k^3) in isolated subprocesses
under SEED = 42, separating warm-up from p50/p99 latency and checking Peak RSS <= 150.0 MiB.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import subprocess
import sys
import time
import numpy as np

SEED = 42
MAX_RSS_MIB = 150.0


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def theoretical_crossover(n: int, k: int = 8, beta: float = 8.0) -> dict[str, float]:
    dense_ops = float(n * n)
    sps_ops = float(2 * n * k + 2 * n)
    bytes_io = float(n * 4 * 3)
    return {
        "n": n,
        "beta_machine": beta,
        "oi_dense": round(dense_ops / max(bytes_io, 1.0), 3),
        "oi_sps": round(sps_ops / max(bytes_io, 1.0), 3),
        "speedup_bound": round(dense_ops / max(sps_ops, 1.0), 2),
    }


def _run_worker(mode: str, n: int, k: int = 8) -> None:
    rng = np.random.default_rng(SEED)
    d_diag = np.full(n, 2.0, dtype=np.float32)
    u_mat = rng.normal(0.0, 0.25, size=(n, k)).astype(np.float32)
    rhs = rng.normal(0.0, 1.0, size=n).astype(np.float32)
    lat_ms: list[float] = []
    status = "IMPLEMENTED"

    if mode == "dense":
        a_dense = np.diag(d_diag) + (u_mat @ u_mat.T)
        for _ in range(5):
            _ = np.linalg.solve(a_dense, rhs)
        for _ in range(50):
            t0 = time.perf_counter()
            _ = np.linalg.solve(a_dense, rhs)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    elif mode == "icso":
        if importlib.util.find_spec("icso") is None:
            status = "[PLANNED / SKIPPED - MISSING ARTIFACT: icso]"
        else:
            import icso
            op = icso.ICSOOperator()
            for _ in range(5):
                _ = op.woodbury_solve(d_diag, u_mat, rhs)
            for _ in range(50):
                t0 = time.perf_counter()
                _ = op.woodbury_solve(d_diag, u_mat, rhs)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    rss = _peak_rss_mib()
    payload = {
        "mode": mode,
        "status": status,
        "seed": SEED,
        "p50_ms": round(float(np.percentile(lat_ms, 50)), 4) if lat_ms else None,
        "p99_ms": round(float(np.percentile(lat_ms, 99)), 4) if lat_ms else None,
        "peak_rss_mib": round(rss, 3),
        "rss_ok": rss <= MAX_RSS_MIB,
        **theoretical_crossover(n, k=k),
    }
    print(json.dumps(payload))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", default="dense")
    parser.add_argument("--n", type=int, default=256)
    args = parser.parse_args()

    if args.worker:
        _run_worker(args.mode, args.n)
        return

    results = []
    for n in [64, 256, 1024]:
        for mode in ["dense", "icso"]:
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", "--mode", mode, "--n", str(n)],
                check=True,
                capture_output=True,
                text=True,
            )
            results.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
