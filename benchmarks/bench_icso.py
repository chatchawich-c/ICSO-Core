#!/usr/bin/env python3
"""Isolated subprocess benchmark for ICSO (SEED=42, Warm-up separated, Wheel < 5 MiB, RSS <= 150 MiB)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import subprocess
import sys
import time
import numpy as np

SEED = 42
MAX_WHEEL_BYTES = 5 * 1024 * 1024
MAX_RSS_MIB = 150.0


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _run_worker() -> None:
    import icso

    rng = np.random.default_rng(SEED)
    n = 256
    signal = rng.normal(1.0, 0.3, size=n).astype(np.float32)
    edge_u = np.arange(0, n - 1, dtype=np.uintp)
    edge_v = np.arange(1, n, dtype=np.uintp)
    edge_w = np.full(n - 1, 0.25, dtype=np.float32)
    d_diag = np.ones(n, dtype=np.float32)

    op = icso.ICSOOperator()

    # Warm-up (excluded from latency stats)
    for _ in range(10):
        op.step(signal, edge_u, edge_v, edge_w, d_diag, rank_u=0.45)
        op.chatterjee(signal, np.sin(signal))

    lat_5stage_ms = []
    lat_xi_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        res = op.step(signal, edge_u, edge_v, edge_w, d_diag, rank_u=0.45)
        lat_5stage_ms.append((time.perf_counter() - t0) * 1000.0)
        assert abs(res["conserved_sum"] - 1.0) < 1e-3

        t1 = time.perf_counter()
        xi, _ = op.chatterjee(signal, np.sin(signal))
        lat_xi_ms.append((time.perf_counter() - t1) * 1000.0)
        assert xi > 0.5

    rss_mib = _peak_rss_mib()
    payload = {
        "seed": SEED,
        "n_nodes": n,
        "stage5_p50_ms": float(np.percentile(lat_5stage_ms, 50)),
        "stage5_p99_ms": float(np.percentile(lat_5stage_ms, 99)),
        "chatterjee_p50_ms": float(np.percentile(lat_xi_ms, 50)),
        "chatterjee_p99_ms": float(np.percentile(lat_xi_ms, 99)),
        "peak_rss_mib": round(rss_mib, 3),
        "rss_ok": rss_mib <= MAX_RSS_MIB,
    }
    print(json.dumps(payload, indent=2))
    if not payload["rss_ok"]:
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--wheel-dir", default="target/wheels")
    args = parser.parse_args()

    if args.worker:
        _run_worker()
        return

    wheels = glob.glob(os.path.join(args.wheel_dir, "*.whl"))
    if wheels:
        for w in wheels:
            sz = os.path.getsize(w)
            print(f"Wheel: {os.path.basename(w)} = {sz / (1024 * 1024):.3f} MiB")
            if sz >= MAX_WHEEL_BYTES:
                sys.exit(f"ERROR: wheel {w} exceeds 5 MiB ({sz} bytes)")

    proc = subprocess.run(
        [sys.executable, __file__, "--worker"],
        check=True,
        capture_output=True,
        text=True,
    )
    print(proc.stdout)


if __name__ == "__main__":
    main()
