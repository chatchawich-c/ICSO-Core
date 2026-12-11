"""[IMPLEMENTED_SCAFFOLD] Paper 23 Dual-Brain Neuro-Symbolic Edge Copilot: Zero-Copy mmap Loader.

Replaces JSON weight/index loading in `paper23_dual_brain_copilot_live.py` with
`mmap` binary mapping and explicit error raising (zero silent fallback).
"""

from __future__ import annotations

import mmap
import os
import struct
import tempfile
from pathlib import Path
import numpy as np

MAGIC = b"P23M"
HEADER_FMT = "<4sIIQ"  # magic, version, dtype_code (1=f32), num_elements
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def write_mmap_binary(path: str | Path, array: np.ndarray) -> Path:
    arr = np.ascontiguousarray(array, dtype=np.float32).ravel()
    p = Path(path)
    with p.open("wb") as fh:
        fh.write(struct.pack(HEADER_FMT, MAGIC, 1, 1, arr.size))
        fh.write(arr.tobytes())
    return p


class MmapBinaryArtifact:
    """Zero-copy read-only mmap view over a binary float32 tensor file."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"[MISSING ARTIFACT] Paper 23 binary not found: {p}")
        self._fh = p.open("rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self._mm) < HEADER_SIZE:
            self.close()
            raise ValueError("Corrupt binary header: file smaller than header")
        magic, version, dtype_code, count = struct.unpack_from(HEADER_FMT, self._mm, 0)
        if magic != MAGIC or dtype_code != 1:
            self.close()
            raise ValueError(f"Invalid header magic={magic!r} version={version} dtype={dtype_code}")
        self.array = np.frombuffer(self._mm, dtype=np.float32, count=count, offset=HEADER_SIZE)

    def close(self) -> None:
        self.array = None
        if hasattr(self, "_mm") and self._mm is not None:
            self._mm.close()
        if hasattr(self, "_fh") and self._fh is not None:
            self._fh.close()


def smoke_test() -> None:
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="p23_mmap_", suffix=".bin")
    os.close(tmp_fd)
    try:
        src = np.array([1.25, -0.5, 3.5, 42.0], dtype=np.float32)
        write_mmap_binary(tmp_path, src)
        art = MmapBinaryArtifact(tmp_path)
        assert np.allclose(art.array, src), "mmap roundtrip mismatch"
        art.close()
        try:
            MmapBinaryArtifact(tmp_path + ".missing")
            raise AssertionError("Expected FileNotFoundError on missing binary")
        except FileNotFoundError:
            pass
        print("PAPER23_MMAP_SMOKE_OK")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    smoke_test()
