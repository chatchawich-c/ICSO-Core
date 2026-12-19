"""Certified-eProcess: Certified Anytime-Valid Streaming Alarm backed by icso Rust wheel."""

from __future__ import annotations

from .._bridge import load_core_wheel


class CertifiedAlarmMonitor:
    """Anytime-valid Rank e-Process monitor with <= alpha false alarm guarantee."""

    def __init__(self, alpha: float = 0.05, lambda_bet: float = 0.5) -> None:
        self.alpha = float(alpha)
        self.lambda_bet = float(lambda_bet)
        icso = load_core_wheel("icso")
        if icso is not None:
            self._guard = icso.RankEProcessGuard(alpha=self.alpha, lambda_bet=self.lambda_bet)
            self.backend = "rust_wheel"
        else:
            self._guard = None
            self._wealth = 1.0
            self.backend = "python_fallback"

    def update(self, u_value: float) -> bool:
        u = float(min(max(u_value, 1e-12), 1.0 - 1e-12))
        if self._guard is not None:
            return bool(self._guard.update(u))
        self._wealth *= 1.0 + self.lambda_bet * (2.0 * u - 1.0)
        return self._wealth >= (1.0 / self.alpha)
