"""Export both Interchange (manifest.json + .npz) and Edge Binary (.icso)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from icso_model_spec import ModelSpecManifest, encode_edge_binary, save_interchange


def export_model_bundle(
    out_dir: str | Path,
    manifest: ModelSpecManifest,
    tensors: dict[str, np.ndarray],
    *,
    edge_dtype: str = "float64",
    model_kind_id: int = 1,
) -> Path:
    root = Path(out_dir)
    save_interchange(root, manifest, tensors)
    edge_path = root / "model.icso"
    encode_edge_binary(tensors, model_kind=model_kind_id, dtype=edge_dtype, out_path=edge_path)
    return edge_path
