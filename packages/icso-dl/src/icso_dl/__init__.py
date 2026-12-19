"""icso-dl: AMP fp32/fp64-guarded Physics-Informed Deep Learning Blocks (Pure-NumPy + optional PyTorch)."""

from dataclasses import dataclass

from .adapters.elora import ELoRALinear
from .blocks.lindblad_cell import LindbladAgingCell
from .blocks.ph_residual import DiscreteGradPhResidual
from .export import export_dl_weights
from .heads.tropical_arrhenius import TropicalArrheniusHead
from .losses.sheaf_curvature import SheafCurvatureLoss


@dataclass(frozen=True)
class DlBlockSpec:
    name: str
    paper: str
    amp_fp32_guarded: bool = True


BLOCKS = (
    DlBlockSpec("DiscreteGradPhResidual", "AVF-PH-Sheaf (ICSO-Core AVF Port-Hamiltonian)", True),
    DlBlockSpec("SheafCurvatureLoss", "Sheaf-Curvature (InvariaCore)", True),
    DlBlockSpec("LindbladAgingCell", "Lindblad-Aging (StromaCore)", True),
    DlBlockSpec("TropicalArrheniusHead", "Tropical-Arrhenius (ICSO-Core)", True),
    DlBlockSpec("E-LoRA", "Entanglement-Rank (AetioCore / CoreHub)", False),
)

__all__ = [
    "BLOCKS",
    "DlBlockSpec",
    "DiscreteGradPhResidual",
    "ELoRALinear",
    "LindbladAgingCell",
    "SheafCurvatureLoss",
    "TropicalArrheniusHead",
    "export_dl_weights",
]
