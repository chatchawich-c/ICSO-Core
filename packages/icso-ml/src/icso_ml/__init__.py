"""icso-ml: Layer-3 Python ML library bridging *Core Rust wheels."""

from ._bridge import get_backend_report, load_core_wheel

__all__ = ["get_backend_report", "load_core_wheel"]
