"""Weight export aligned with icso-model-spec (manifest.json + weights.npz)."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np


def export_dl_weights(
    out_dir: str | Path,
    tensors: dict[str, np.ndarray],
    *,
    model_kind: str = "icso_dl_hybrid",
    dtype: str = "float64",
    amp_guard: str = "fp32_fp64_guarded",
    schema_version: str = "1.0.0",
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export DL block weights to manifest.json + weights.npz (safetensors-ready)."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    np_dt = np.float64 if dtype == "float64" else np.float32
    clean_tensors = {k: np.ascontiguousarray(v, dtype=np_dt) for k, v in tensors.items()}
    manifest: dict[str, Any] = {
        "schema_version": schema_version,
        "model_kind": model_kind,
        "dtype": dtype,
        "amp_guard": amp_guard,
        "tensor_keys": sorted(clean_tensors.keys()),
        "safetensors_ready": True,
    }
    if extra:
        manifest["extra"] = extra
    m_path = root / "manifest.json"
    w_path = root / "weights.npz"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    np.savez(w_path, **clean_tensors)
    return m_path, w_path
