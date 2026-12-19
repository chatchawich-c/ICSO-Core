"""SheafCurvatureLoss: Differentiable Cellular Sheaf Dirichlet & Sectional Curvature Loss."""
from __future__ import annotations
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


class SheafCurvatureLoss:
    """Computes sparse Cellular Sheaf Dirichlet energy E_F(x) = sum_e ||F_u x_u - F_v x_v||_2^2."""

    def __init__(self, guard_dtype: str = "float64") -> None:
        self.guard_dtype = guard_dtype

    def forward_numpy(
        self,
        x: np.ndarray,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        r_src: np.ndarray | None = None,
        r_dst: np.ndarray | None = None,
    ) -> float:
        """Evaluate sparse sheaf Dirichlet energy over node features x of shape (N, d)."""
        dt_np = np.float64 if self.guard_dtype == "float64" else np.float32
        xf = np.asarray(x, dtype=dt_np)
        xs = xf[edge_src]
        xd = xf[edge_dst]
        if r_src is not None:
            xs = np.einsum("eij,ej->ei", np.asarray(r_src, dtype=dt_np), xs)
        if r_dst is not None:
            xd = np.einsum("eij,ej->ei", np.asarray(r_dst, dtype=dt_np), xd)
        diff = xs - xd
        return float(np.sum(diff * diff))

    def __call__(self, x, edge_src, edge_dst, r_src=None, r_dst=None):
        if HAS_TORCH and isinstance(x, torch.Tensor):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.to(torch.float32 if self.guard_dtype == "float32" else torch.float64)
                xs, xd = xf[edge_src], xf[edge_dst]
                if r_src is not None:
                    xs = torch.bmm(r_src.to(xf.dtype), xs.unsqueeze(-1)).squeeze(-1)
                if r_dst is not None:
                    xd = torch.bmm(r_dst.to(xf.dtype), xd.unsqueeze(-1)).squeeze(-1)
                diff = xs - xd
                return torch.sum(diff * diff)
        return self.forward_numpy(x, edge_src, edge_dst, r_src, r_dst)
