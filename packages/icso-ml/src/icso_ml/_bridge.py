"""Bridge to *Core Rust wheels with strict minimum version enforcement and backend reporting."""

from __future__ import annotations

import importlib
from typing import Any

MIN_WHEEL_VERSIONS: dict[str, tuple[int, ...]] = {
    "anemocore": (0, 3, 7),
    "stromacore": (0, 1, 4),
    "invariacore": (0, 2, 4),
    "aetiocore_sem": (0, 1, 8),
    "icso": (0, 1, 4),
}

RUST_BOUND_FUNCTIONS: dict[str, str] = {
    "circular_tobit_eval": "anemocore",
    "born_hermite_eval": "anemocore",
    "lyapunov_margin": "icso",
    "certified_log_e_process": "icso",
    "tightened_safe_projection": "icso",
    "ph_avf_step": "icso",
    "logq_frame": "anemocore",
    "antipodal_coincidence_check": "icso",
    "conformal_survival": "anemocore",
    "pontryagin_shadow_derate": "icso",
    "pi_cons_fk_clamp": "icso",
    "fisher_rao_stroma": "stromacore",
    "scattering_modwt": "anemocore",
    "rank_dag": "aetiocore_sem",
}

# Modules verified in Batch 6 as Rust-only (no PyO3 bindings yet) -> explicit python_fallback
PYTHON_FALLBACK_MODULES: tuple[str, ...] = (
    "causal_jnf",
    "arrhenius_stochastic",
    "eyring_vft_sheaf",
    "flash_temp_grating",
    "sheaf_obstruction",
    "tropical_sheaf",
    "born_aci_drift",
    "stroma_wavelet",
    "lindblad_aging",
    "anemo_fatigue",
    "invaria_sheaf",
    "anemo_wake_sheaf",
    "stroma_spectral",
    "anemo_scada",
    "cdf53_telemetry",
    "scale_separated_dag",
)


def _parse_ver(v: str) -> tuple[int, ...]:
    parts = []
    for tok in str(v).split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        if digits:
            parts.append(int(digits))
    return tuple(parts)


def load_core_wheel(pkg_name: str) -> Any | None:
    """Import a *Core wheel only if its __version__ >= MIN_WHEEL_VERSIONS[pkg_name]."""
    min_ver = MIN_WHEEL_VERSIONS[pkg_name]
    try:
        mod = importlib.import_module(pkg_name)
    except ImportError:
        return None
    ver_str = getattr(mod, "__version__", "0.0.0")
    if _parse_ver(ver_str) < min_ver:
        raise RuntimeError(
            f"Refusing stale global {pkg_name}=={ver_str}; require >= {'.'.join(map(str, min_ver))}"
        )
    return mod


def get_backend_report() -> dict[str, Any]:
    """Return explicit per-package versions and per-function rust_wheel vs python_fallback status."""
    versions: dict[str, str] = {}
    loaded: dict[str, bool] = {}
    for pkg in MIN_WHEEL_VERSIONS:
        mod = load_core_wheel(pkg)
        loaded[pkg] = mod is not None
        versions[pkg] = getattr(mod, "__version__", "NOT_INSTALLED") if mod is not None else "NOT_INSTALLED"

    functions: dict[str, str] = {}
    for fn_key, pkg in RUST_BOUND_FUNCTIONS.items():
        functions[fn_key] = "rust_wheel" if loaded[pkg] else "python_fallback"
    for fn_key in PYTHON_FALLBACK_MODULES:
        functions[fn_key] = "python_fallback"

    return {"wheel_versions": versions, "functions": functions}
