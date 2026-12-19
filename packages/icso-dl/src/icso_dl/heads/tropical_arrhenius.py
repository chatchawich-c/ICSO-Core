"""TropicalArrheniusHead: Overflow/underflow-safe smooth log-sum-exp Tropical-Arrhenius head."""
from __future__ import annotations
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


class TropicalArrheniusHead:
    """Computes log-rate g(T) = log sum_k exp(ln_A_k - c_k / T) via stabilized log-sum-exp."""

    def __init__(self, ln_a: np.ndarray | list[float], c_act: np.ndarray | list[float], guard_dtype: str = "float64") -> None:
        self.ln_a = np.asarray(ln_a, dtype=np.float64)
        self.c_act = np.asarray(c_act, dtype=np.float64)
        self.guard_dtype = guard_dtype

    def forward_numpy(self, temp_k: np.ndarray) -> np.ndarray:
        t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)[..., None]
        logits = self.ln_a[None, :] - self.c_act[None, :] / t
        m = np.max(logits, axis=-1, keepdims=True)
        out = m.squeeze(-1) + np.log(np.sum(np.exp(logits - m), axis=-1))
        return out.astype(np.float64 if self.guard_dtype == "float64" else np.float32)

    def tropical_envelope(self, temp_k: np.ndarray) -> np.ndarray:
        t = np.maximum(np.asarray(temp_k, dtype=np.float64), 1.0)[..., None]
        return np.max(self.ln_a[None, :] - self.c_act[None, :] / t, axis=-1)

    def __call__(self, temp_k):
        if HAS_TORCH and isinstance(temp_k, torch.Tensor):
            with torch.amp.autocast(device_type=temp_k.device.type, enabled=False):
                t = torch.clamp(temp_k.to(torch.float64), min=1.0).unsqueeze(-1)
                ln_a = torch.as_tensor(self.ln_a, device=t.device, dtype=torch.float64)
                c_act = torch.as_tensor(self.c_act, device=t.device, dtype=torch.float64)
                out = torch.logsumexp(ln_a - c_act / t, dim=-1)
                return out.to(torch.float32 if self.guard_dtype == "float32" else torch.float64)
        return self.forward_numpy(temp_k)
