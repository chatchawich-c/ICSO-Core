"""icso-model-spec: Interchange & 32-byte aligned Edge Binary (.icso) serialization."""

from .edge_binary import (
    EDGE_HEADER_SIZE,
    EDGE_MAGIC,
    EDGE_VERSION,
    decode_edge_binary,
    encode_edge_binary,
)
from .manifest import ModelSpecManifest, load_interchange, save_interchange

__all__ = [
    "EDGE_HEADER_SIZE",
    "EDGE_MAGIC",
    "EDGE_VERSION",
    "ModelSpecManifest",
    "decode_edge_binary",
    "encode_edge_binary",
    "load_interchange",
    "save_interchange",
]
