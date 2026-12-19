"""Flat Little-Endian Edge Binary (.icso) with 32-byte header and 8-byte aligned sections."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

EDGE_MAGIC = b"ICSO"
EDGE_VERSION = 1
EDGE_HEADER_SIZE = 32
_HEADER_FMT = "<4sHHIIIIQ"  # 4 + 2 + 2 + 4 + 4 + 4 + 4 + 8 = 32 bytes
_SEC_HDR_FMT = "<4sIII"  # 16 bytes (8-byte aligned)

DTYPE_F32 = 0
DTYPE_F64 = 1


def _pad8(data: bytes) -> bytes:
    rem = len(data) % 8
    return data if rem == 0 else data + b"\x00" * (8 - rem)


def encode_edge_binary(
    sections: dict[str, np.ndarray],
    *,
    model_kind: int = 1,
    dtype: str = "float64",
    out_path: str | Path | None = None,
) -> bytes:
    """Encode named 1D/ND numeric arrays into flat little-endian .icso binary."""
    use_f64 = dtype == "float64"
    flags_dtype = DTYPE_F64 if use_f64 else DTYPE_F32
    np_dt = np.dtype("<f8") if use_f64 else np.dtype("<f4")

    payload_parts: list[bytes] = []
    for name, arr in sections.items():
        tag = name.encode("ascii")[:4].ljust(4, b"\x00")
        arr_le = np.ascontiguousarray(arr, dtype=np_dt).ravel()
        raw = arr_le.tobytes(order="C")
        sec_hdr = struct.pack(_SEC_HDR_FMT, tag, flags_dtype, int(arr_le.size), len(raw))
        payload_parts.append(sec_hdr)
        payload_parts.append(_pad8(raw))

    payload = b"".join(payload_parts)
    crc32 = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        _HEADER_FMT,
        EDGE_MAGIC,
        EDGE_VERSION,
        flags_dtype,
        int(model_kind),
        len(payload),
        crc32,
        len(sections),
        0,
    )
    blob = header + payload
    if out_path is not None:
        Path(out_path).write_bytes(blob)
    return blob


def decode_edge_binary(blob: bytes | str | Path) -> tuple[dict[str, int | str], dict[str, np.ndarray]]:
    """Decode and verify CRC32 + 8-byte alignment of an .icso edge binary."""
    if isinstance(blob, (str, Path)):
        raw_bytes = Path(blob).read_bytes()
    else:
        raw_bytes = bytes(blob)

    if len(raw_bytes) < EDGE_HEADER_SIZE:
        raise ValueError(f"Buffer too short for 32-byte header: {len(raw_bytes)}")

    magic, version, flags_dtype, model_kind, payload_len, crc32, n_sections, reserved = struct.unpack(
        _HEADER_FMT, raw_bytes[:EDGE_HEADER_SIZE]
    )
    if magic != EDGE_MAGIC:
        raise ValueError(f"Invalid magic: {magic!r}")
    if len(raw_bytes) != EDGE_HEADER_SIZE + payload_len:
        raise ValueError("Payload length mismatch")

    payload = raw_bytes[EDGE_HEADER_SIZE:]
    if len(payload) % 8 != 0:
        raise ValueError("Payload is not 8-byte aligned")
    calc_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if calc_crc != crc32:
        raise ValueError(f"CRC32 mismatch: expected {crc32:#010x}, got {calc_crc:#010x}")

    out: dict[str, np.ndarray] = {}
    offset = 0
    for _ in range(n_sections):
        if offset + 16 > len(payload):
            raise ValueError("Truncated section header")
        tag_b, sec_dtype, n_elems, sec_raw_len = struct.unpack(_SEC_HDR_FMT, payload[offset : offset + 16])
        offset += 16
        padded_len = ((sec_raw_len + 7) // 8) * 8
        if offset + padded_len > len(payload):
            raise ValueError("Truncated section payload")
        np_dt = np.dtype("<f8") if sec_dtype == DTYPE_F64 else np.dtype("<f4")
        arr = np.frombuffer(payload[offset : offset + sec_raw_len], dtype=np_dt, count=n_elems).copy()
        name = tag_b.rstrip(b"\x00").decode("ascii")
        out[name] = arr
        offset += padded_len

    meta: dict[str, int | str] = {
        "version": version,
        "dtype": "float64" if (flags_dtype & 1) else "float32",
        "model_kind": model_kind,
        "n_sections": n_sections,
        "crc32": crc32,
        "reserved": reserved,
    }
    return meta, out
