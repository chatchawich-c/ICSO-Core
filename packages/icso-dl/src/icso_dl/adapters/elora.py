"""ELoRALinear: Epoch-scheduled Renyi-2 spectral rank-floor LoRA adapter."""
from __future__ import annotations
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


class ELoRALinear:
    """Low-rank adapter W + (alpha/r) * B @ diag(mask) @ A with stop-grad rank scheduling."""

    def __init__(self, in_features: int, out_features: int, rank: int = 8, alpha: float = 8.0, seed: int = 42) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(alpha)
        rng = np.random.default_rng(seed)
        self.weight = rng.normal(0.0, 0.1, size=(out_features, in_features))
        self.lora_a = rng.normal(0.0, 0.05, size=(rank, in_features))
        self.lora_b = np.zeros((out_features, rank), dtype=np.float64)
        self.lora_b[: min(out_features, rank), : min(out_features, rank)] = 0.05 * np.eye(min(out_features, rank))
        self.rank_mask = np.ones(rank, dtype=np.float64)

    @staticmethod
    def renyi2_effective_rank(spectrum: np.ndarray) -> float:
        """Compute Renyi-2 spectral rank r_2 = (sum s_i^2)^2 / sum s_i^4."""
        s2 = np.square(np.asarray(spectrum, dtype=np.float64))
        tot = float(np.sum(s2))
        if tot <= 1e-15:
            return 1.0
        return float((tot * tot) / max(float(np.sum(s2 * s2)), 1e-30))

    def update_rank_mask(self, spectrum: np.ndarray, min_rank: int = 1) -> int:
        """Update non-differentiable binary mask between epochs (never inside autograd)."""
        r_eff = int(np.ceil(self.renyi2_effective_rank(spectrum)))
        k_active = max(min_rank, min(self.rank, r_eff))
        mask = np.zeros(self.rank, dtype=np.float64)
        mask[:k_active] = 1.0
        self.rank_mask = mask
        return k_active

    def forward_numpy(self, x: np.ndarray) -> np.ndarray:
        xf = np.asarray(x, dtype=np.float64)
        base = xf @ self.weight.T
        scale = self.alpha / max(self.rank, 1)
        adapt = ((xf @ self.lora_a.T) * self.rank_mask) @ self.lora_b.T
        return base + scale * adapt

    def __call__(self, x):
        if HAS_TORCH and isinstance(x, torch.Tensor):
            w = torch.as_tensor(self.weight, device=x.device, dtype=x.dtype)
            a = torch.as_tensor(self.lora_a, device=x.device, dtype=x.dtype)
            b = torch.as_tensor(self.lora_b, device=x.device, dtype=x.dtype)
            m = torch.as_tensor(self.rank_mask, device=x.device, dtype=x.dtype)
            return (x @ w.T) + (self.alpha / max(self.rank, 1)) * (((x @ a.T) * m) @ b.T)
        return self.forward_numpy(x)
