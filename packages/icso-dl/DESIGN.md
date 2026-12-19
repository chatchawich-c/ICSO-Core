# `icso-dl` Design Specification (Dual-License: `MIT OR Apache-2.0`)

## 1. Mathematical Formulation & Numerical Stability
1. **`DiscreteGradPhResidual`:** Implicit-midpoint Average Vector Field (AVF) step on $H(z) = \frac{1}{2} z^\top Q z$:
   $$H(z_{k+1}) - H(z_k) = \nabla_{\text{AVF}} H(z_k, z_{k+1})^\top (z_{k+1} - z_k), \quad \nabla_{\text{AVF}} H = Q \frac{z_k + z_{k+1}}{2}$$
   Zero numerical dissipation when $R = 0$ and $J^\top = -J$.
2. **`SheafCurvatureLoss`:** Sparse edge-list Dirichlet energy $\mathcal{E}_{\mathcal{F}}(x) = \sum_{e=(u,v)} \|R_{u\trianglelefteq e} x_u - R_{v\trianglelefteq e} x_v\|_2^2$.
3. **`LindbladAgingCell`:** Kraus-form CPTP map $\rho_{k+1} = \sum_m K_m \rho_k K_m^\dagger$ with Hermitian PSD projection enforcing $\rho = \rho^\dagger$, $\lambda_{\min}(\rho) \ge 0$, and $\operatorname{Tr}(\rho) = 1$.
4. **`TropicalArrheniusHead`:** Stabilized log-sum-exp $g(T) = m + \ln \sum_k \exp(\ln A_k - c_k / T - m)$ where $m = \max_k (\ln A_k - c_k / T)$, eliminating overflow/underflow for extreme $c_k / T$.
5. **`ELoRALinear`:** Epoch-scheduled Rényi-2 rank floor $r_2 = (\sum s_i^2)^2 / \sum s_i^4$ via `update_rank_mask(spectrum)` outside autograd.

## 2. AMP Guard Policy
- **Group A (AMP Safe):** `ELoRALinear` base/adapter matmuls (`fp16`/`bf16`).
- **Group B (`fp32`/`fp64` Guarded — `torch.amp.autocast(enabled=False)`):** `DiscreteGradPhResidual`, `SheafCurvatureLoss`, `LindbladAgingCell`, `TropicalArrheniusHead` (prevents `exp`/`trace`/energy drift under `fp16`).

## 3. GPU Workstation Test Plan & `icso-burn-backend` Integration
- **GPU Validation:** Compare `fp32` / `bf16` + AMP-guarded `fp32` forward/backward against CUDA `fp64` `torch.autograd.gradcheck` (`rtol <= 1e-5`).
- **Edge Deployment (`icso-burn-backend`):** `export_dl_weights()` emits `manifest.json` (`dtype`, `amp_guard`, `schema_version`) + `weights.npz` aligned with `icso-model-spec` for loading into `icso-dl-rust` / `icso-burn-backend`.
