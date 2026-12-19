"""Contract tests for icso-dl (NumPy math reference + optional PyTorch autograd/AMP)."""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pytest

from icso_dl import (
    DiscreteGradPhResidual,
    ELoRALinear,
    LindbladAgingCell,
    SheafCurvatureLoss,
    TropicalArrheniusHead,
    export_dl_weights,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
SEED = 42


def test_ph_residual_avf_energy_balance():
    rng = np.random.default_rng(SEED)
    blk = DiscreteGradPhResidual(dim=4, dt=0.05, damping=0.0, seed=SEED)
    z0 = rng.normal(size=(8, 4))
    z1 = blk(z0)
    dh = blk.energy(z1) - blk.energy(z0)
    avf_rhs = np.sum(blk.avf_gradient(z0, z1) * (z1 - z0), axis=-1)
    assert np.allclose(dh, avf_rhs, atol=1e-12)
    assert np.allclose(dh, 0.0, atol=1e-12)


def test_sheaf_curvature_loss_zero_on_constant_section():
    loss_fn = SheafCurvatureLoss()
    x = np.ones((5, 3), dtype=np.float64) * 2.5
    src = np.array([0, 1, 2, 3])
    dst = np.array([1, 2, 3, 4])
    assert loss_fn(x, src, dst) == pytest.approx(0.0, abs=1e-12)
    x_anom = x.copy()
    x_anom[2, 0] += 1.5
    assert loss_fn(x_anom, src, dst) > 1.0


def test_lindblad_aging_cell_cptp_invariants():
    cell = LindbladAgingCell(dim=4, gamma=0.1, seed=SEED)
    rho0 = np.diag([0.5, 0.3, 0.15, 0.05])
    rho1 = cell(rho0)
    assert np.allclose(rho1, rho1.T, atol=1e-12)
    assert np.trace(rho1) == pytest.approx(1.0, abs=1e-12)
    assert np.min(np.linalg.eigvalsh(rho1)) >= -1e-12


def test_tropical_arrhenius_overflow_and_sandwich():
    head = TropicalArrheniusHead(ln_a=[18.4, 22.0], c_act=[8500.0, 10200.0])
    temps = np.array([10.0, 260.0, 350.0, 1e5])
    g = head(temps)
    trop = head.tropical_envelope(temps)
    assert np.all(np.isfinite(g))
    assert np.all(g >= trop - 1e-12)
    assert np.all(g <= trop + np.log(2.0) + 1e-12)


def test_elora_renyi2_rank_mask_and_export(tmp_path: Path):
    elora = ELoRALinear(6, 4, rank=8, alpha=8.0, seed=SEED)
    spec = np.array([10.0, 1.0, 0.1, 0.01, 0.0, 0.0, 0.0, 0.0])
    k_act = elora.update_rank_mask(spec, min_rank=1)
    assert 1 <= k_act < 8
    y = elora(np.ones((3, 6), dtype=np.float64))
    assert y.shape == (3, 4)

    m_path, w_path = export_dl_weights(tmp_path, {"weight": elora.weight, "lora_a": elora.lora_a})
    meta = json.loads(m_path.read_text())
    assert meta["schema_version"] == "1.0.0"
    assert meta["dtype"] == "float64"
    assert meta["amp_guard"] == "fp32_fp64_guarded"
    assert w_path.exists()


def test_zero_cuda_isolation():
    ml_toml = Path(__file__).resolve().parents[2] / "icso-ml" / "pyproject.toml"
    assert "torch" not in ml_toml.read_text().lower()
    import icso_ml  # noqa: F401
    assert "torch" not in sys.modules


@pytest.mark.skipif(not HAS_TORCH, reason="[NOT INSTALLED: torch]")
def test_torch_autograd_and_amp_guard():
    import torch
    head = TropicalArrheniusHead(ln_a=[18.4, 22.0], c_act=[8500.0, 10200.0])
    t = torch.tensor([300.0, 350.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: head(x), (t,), eps=1e-6, atol=1e-4)
