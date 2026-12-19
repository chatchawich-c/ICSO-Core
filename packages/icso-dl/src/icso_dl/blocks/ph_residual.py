"""DiscreteGradPhResidual: AVF Port-Hamiltonian residual block with energy balance."""
from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


class DiscreteGradPhResidual:
    """Discrete-Gradient Average Vector Field (AVF) Port-Hamiltonian block.

    Preserves discrete energy balance H(z_{k+1}) - H(z_k) = grad_AVF(H)^T (z_{k+1} - z_k)
    under fp32/fp64 AMP-guarded evaluation. For quadratic H(z) = 0.5 * z^T Q z,
    grad_AVF(H)(z_k, z_{k+1}) = Q * 0.5 * (z_k + z_{k+1}), and skew-symmetric J
    yields exact zero dissipation when R = 0.
    """

    def __init__(self, dim: int, dt: float = 0.05, damping: float = 0.0, seed: int = 42, guard_dtype: str = "float64") -> None:
        self.dim = dim
        self.dt = float(dt)
        self.damping = float(damping)
        self.guard_dtype = guard_dtype
        rng = np.random.default_rng(seed)
        a = rng.normal(0.0, 0.25, size=(dim, dim))
        self.j_skew = 0.5 * (a - a.T)  # skew-symmetric J^T = -J
        q_raw = rng.normal(0.0, 0.25, size=(dim, dim))
        self.q_sym = q_raw.T @ q_raw + 0.1 * np.eye(dim)  # SPD energy metric
        self.r_damp = self.damping * np.eye(dim)

    def energy(self, z: np.ndarray) -> np.ndarray:
        """Compute Hamiltonian H(z) = 0.5 * z^T Q z in guarded fp32/fp64."""
        dt_np = np.float64 if self.guard_dtype == "float64" else np.float32
        zf = np.asarray(z, dtype=dt_np)
        q = self.q_sym.astype(dt_np)
        return 0.5 * np.sum((zf @ q) * zf, axis=-1)

    def avf_gradient(self, z0: np.ndarray, z1: np.ndarray) -> np.ndarray:
        """Exact AVF discrete gradient for quadratic H: Q * (z0 + z1) / 2."""
        dt_np = np.float64 if self.guard_dtype == "float64" else np.float32
        z_mid = 0.5 * (np.asarray(z0, dtype=dt_np) + np.asarray(z1, dtype=dt_np))
        return z_mid @ self.q_sym.astype(dt_np)

    def forward_numpy(self, z0: np.ndarray) -> np.ndarray:
        """Implicit-midpoint AVF step: (I - 0.5*dt*(J-R)*Q) z1 = (I + 0.5*dt*(J-R)*Q) z0."""
        dt_np = np.float64 if self.guard_dtype == "float64" else np.float32
        z0f = np.asarray(z0, dtype=dt_np)
        jr_q = (self.j_skew - self.r_damp).astype(dt_np) @ self.q_sym.astype(dt_np)
        eye = np.eye(self.dim, dtype=dt_np)
        lhs = eye - 0.5 * self.dt * jr_q
        rhs = eye + 0.5 * self.dt * jr_q
        return np.linalg.solve(lhs, rhs @ z0f.T).T

    def __call__(self, z0: Any):
        if HAS_TORCH and isinstance(z0, torch.Tensor):
            with torch.amp.autocast(device_type=z0.device.type, enabled=False):
                z_np = z0.detach().to(torch.float64).cpu().numpy()
                out = self.forward_numpy(z_np)
                return torch.from_numpy(out).to(device=z0.device, dtype=torch.float32 if self.guard_dtype == "float32" else torch.float64)
        return self.forward_numpy(z0)
