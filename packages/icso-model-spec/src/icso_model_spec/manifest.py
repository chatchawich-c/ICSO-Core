"""Interchange manifest and .npz serialization (safetensors-ready)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ModelSpecManifest:
    schema_version: str = "1.0.0"
    model_kind: str = "circular_tobit_gbdt"
    dtype: str = "float64"
    circular_tobit_h: float = 1.0
    bounds_LU: tuple[float, float] = (0.0, 1.0)
    born_hermite_c: list[float] = field(default_factory=lambda: [1.0])
    soe_lambda_w: float = 0.0
    ipcw_quantile: float = 0.95

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "ModelSpecManifest":
        data: dict[str, Any] = json.loads(text)
        if "bounds_LU" in data:
            data["bounds_LU"] = (float(data["bounds_LU"][0]), float(data["bounds_LU"][1]))
        return cls(**data)


def save_interchange(
    out_dir: str | Path,
    manifest: ModelSpecManifest,
    tensors: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    """Save manifest.json and weights.npz into out_dir."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    m_path = root / "manifest.json"
    w_path = root / "weights.npz"
    m_path.write_text(manifest.to_json(), encoding="utf-8")
    np.savez(w_path, **{k: np.ascontiguousarray(v) for k, v in tensors.items()})
    return m_path, w_path


def load_interchange(out_dir: str | Path) -> tuple[ModelSpecManifest, dict[str, np.ndarray]]:
    """Load manifest.json and weights.npz from out_dir."""
    root = Path(out_dir)
    manifest = ModelSpecManifest.from_json((root / "manifest.json").read_text(encoding="utf-8"))
    with np.load(root / "weights.npz", allow_pickle=False) as npz:
        tensors = {k: np.array(npz[k], copy=True) for k in npz.files}
    return manifest, tensors
