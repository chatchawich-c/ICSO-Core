# icso-dl (Scaffold — Zero-CUDA / No `torch` Imported Yet)

Design specification for Pure-PyTorch GPU Ops:
- **AMP fp32-guarded zones:** `inv_mills_ratio`, Born-Hermite normalization, and Port-Hamiltonian energy checks remain strictly `float32`/`float64` outside `autocast`.
- **3-Group Backprop Screening:**
  1. Group A: Unconstrained feature encoders (`AMP` safe)
  2. Group B: Physics/spectral projection heads (`fp32`-guarded)
  3. Group C: Certified safety/boundary clamps (`stop-grad` or implicit IFT)
- **5 Drop-in Blocks:**
  1. `DiscreteGradPhResidual` (AVF-PH-Sheaf: `ICSO-Core` AVF Port-Hamiltonian Sheaf Integrator)
  2. `SheafCurvatureLoss` (Sheaf-Curvature: `InvariaCore` discrete sectional curvature)
  3. `LindbladAgingCell` (Lindblad-Aging: `StromaCore` CPTP Lindblad degradation cell)
  4. `TropicalArrheniusHead` (Tropical-Arrhenius: `ICSO-Core` tropical log-sum-exp Arrhenius head)
  5. `E-LoRA` (Entanglement-Rank: `AetioCore` / `CoreHub` rank-adaptive LoRA)

> **PyPI Distribution:** Version `0.1.0`, published separately from `icso` (`pip install icso-dl`).
