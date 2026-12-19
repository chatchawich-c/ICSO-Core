"""LindbladAgingCell: CPTP-preserving density-matrix aging cell (Hermitian, PSD, Tr=1)."""
from __future__ import annotations
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


class LindbladAgingCell:
    """Kraus-form CPTP aging evolution on density matrices rho: sum_k K_k rho K_k^dagger = rho_next."""

    def __init__(self, dim: int = 4, gamma: float = 0.05, seed: int = 42, guard_dtype: str = "float64") -> None:
        self.dim = dim
        self.gamma = float(gamma)
        self.guard_dtype = guard_dtype
        rng = np.random.default_rng(seed)
        # Construct exact trace-preserving Kraus operators K0, K1: K0^T K0 + K1^T K1 = I
        l_op = rng.normal(0.0, 0.2, size=(dim, dim))
        l_op = l_op / max(float(np.linalg.norm(l_op, ord=2)), 1.0)
        k1 = np.sqrt(self.gamma) * l_op
        rem = np.eye(dim) - k1.T @ k1
        eigvals, eigvecs = np.linalg.eigh(0.5 * (rem + rem.T))
        k0 = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0))) @ eigvecs.T
        self.kraus_ops = [k0, k1]

    @staticmethod
    def project_cptp_state(rho: np.ndarray) -> np.ndarray:
        """Project matrix onto Hermitian PSD cone with unit trace."""
        h = 0.5 * (rho + np.swapaxes(rho.conj(), -1, -2))
        w, v = np.linalg.eigh(h)
        w = np.maximum(w, 0.0)
        w = w / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
        return (v * w[..., None, :]) @ np.swapaxes(v.conj(), -1, -2)

    def forward_numpy(self, rho: np.ndarray) -> np.ndarray:
        dt_np = np.float64 if self.guard_dtype == "float64" else np.float32
        rf = np.asarray(rho, dtype=dt_np)
        out = np.zeros_like(rf)
        for k in self.kraus_ops:
            kd = k.astype(dt_np)
            out = out + kd @ rf @ kd.T
        return self.project_cptp_state(out)

    def __call__(self, rho):
        if HAS_TORCH and isinstance(rho, torch.Tensor):
            with torch.amp.autocast(device_type=rho.device.type, enabled=False):
                out = self.forward_numpy(rho.detach().to(torch.float64).cpu().numpy())
                return torch.from_numpy(out).to(device=rho.device, dtype=torch.float32 if self.guard_dtype == "float32" else torch.float64)
        return self.forward_numpy(rho)
