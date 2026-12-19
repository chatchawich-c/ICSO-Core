"""Offline Quantization Drift Auditor (Q4_K_M / IQ4_XS vs FP16/Q8_0 baseline)."""
from __future__ import annotations
import argparse, importlib.util, json
from pathlib import Path
from typing import Any
import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


def audit_quant_drift(baseline_logits: np.ndarray, quant_logits: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Compare baseline vs quantized logits across KL, JS, cosine, Top-1/Top-5, MaxAbs, and Anytime e-Process."""
    b = np.asarray(baseline_logits, dtype=np.float64)
    q = np.asarray(quant_logits, dtype=np.float64)
    p = np.clip(_softmax(b), 1e-12, 1.0)
    r = np.clip(_softmax(q), 1e-12, 1.0)
    m = 0.5 * (p + r)

    kl_div = float(np.mean(np.sum(p * np.log(p / r), axis=-1)))
    js_div = float(np.mean(0.5 * np.sum(p * np.log(p / m), axis=-1) + 0.5 * np.sum(r * np.log(r / m), axis=-1)))
    cos_num = np.sum(b * q, axis=-1)
    cos_den = np.maximum(np.linalg.norm(b, axis=-1) * np.linalg.norm(q, axis=-1), 1e-12)
    cosine = float(np.mean(cos_num / cos_den))

    top1_agree = float(np.mean(np.argmax(b, axis=-1) == np.argmax(q, axis=-1)))
    k5 = min(5, b.shape[-1])
    top5_b = np.argsort(b, axis=-1)[:, -k5:]
    top5_q = np.argsort(q, axis=-1)[:, -k5:]
    top5_agree = float(np.mean([len(set(top5_b[i]) & set(top5_q[i])) / k5 for i in range(len(b))]))
    max_abs = float(np.max(np.abs(b - q)))

    # Anytime Rank e-Process Alarm on per-sample JS drift
    per_js = 0.5 * np.sum(p * np.log(p / m), axis=-1) + 0.5 * np.sum(r * np.log(r / m), axis=-1)
    p_vals = 1.0 - np.exp(-60.0 * per_js)
    has_icso = importlib.util.find_spec("icso") is not None
    alarm = False
    e_val = 1.0
    if has_icso:
        from icso import RankEProcessGuard
        guard = RankEProcessGuard(alpha=alpha, lambda_bet=0.5)
        for pv in p_vals:
            if guard.update(float(max(1e-6, min(1.0, pv)))):
                alarm = True
        e_val = float(getattr(guard, "wealth", getattr(guard, "e_value", 1.0 / alpha if alarm else 1.0)))
        backend = "rust_wheel"
    else:
        for pv in p_vals:
            u = float(max(1e-6, min(1.0, pv)))
            e_val *= max(1e-6, 1.0 + 0.5 * (2.0 * u - 1.0))
            if e_val >= 1.0 / alpha:
                alarm = True
        backend = "python_fallback"

    return {
        "n_samples": int(len(b)),
        "kl_divergence": kl_div,
        "js_divergence": js_div,
        "cosine_similarity": cosine,
        "top1_agreement": top1_agree,
        "top5_agreement": top5_agree,
        "max_abs_error": max_abs,
        "e_process_alarm": alarm,
        "e_value": float(e_val),
        "backend": backend,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline Q4_K_M / IQ4_XS quantization drift auditor")
    ap.add_argument("--baseline", required=True, help="Path to baseline.npz (key 'logits')")
    ap.add_argument("--quantized", required=True, help="Path to quantized.npz (key 'logits')")
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args()
    b = np.load(args.baseline)["logits"]
    q = np.load(args.quantized)["logits"]
    rep = audit_quant_drift(b, q)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
