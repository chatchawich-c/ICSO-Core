# `[PLANNED]` Q1 Research Paper Outline — ICSO (`icso-core`)

## Title Positioning
**Invariant Causal Sheaf-Operator (ICSO): A White-Box, Linear-Time Post-Transformer Architecture for Physical, Causal, and Adversarial Dynamical Systems**

> **Scope Clarification:** ICSO is **not** a general-purpose autoregressive LLM. It is a deterministic, white-box, `#![no_std]` Pure-Rust compute operator designed for physical, causal, and adversarial dynamical systems (e.g., wind farm SCADA/Lidar telemetry, financial microstructure/basis anomalies, and industrial PLC closed-loop edge control).

---

## Abstract `[PLANNED]`
- **Motivation:** Quadratic self-attention ($O(T^2)$) in Transformer / PatchTST / TFT and opaque gradient-boosted ensembles (XGBoost / LightGBM / CatBoost / NGBoost) lack closed-form conservation invariants, anytime-valid sequential Type-I error bounds, and sub-millisecond deterministic execution under strict edge memory budgets (`Peak RSS <= 150.0 MiB`, Wheel `< 5 MiB`).
- **Architecture:** `icso-core` composes five white-box mathematical stages in linear time $O(n + |E| + p k^2)$ with Zero-Heap hot paths (`#![no_std]`): $\mathcal{L}_{\text{spec}}$ (OD-SCSA), $\mathcal{S}_{\text{sch}}$ (Sheaf-Schrödinger + $L_1$-Theil-Sen), $\mathcal{G}_{\text{SPS}}$ (Matrix-Free SEM–PCA–Sheaf & Woodbury-SEM), $\mathcal{C}_{\text{ACI}}$ (Born-Weibull + Online ACI + Rank $e$-Process + Fokker-Planck spectral gap), and $\Pi_{\text{cons}}$ (Exact box-simplex conservation projection).
- **Real-World & Edge Validation:** Designed for head-to-head benchmarking on `RED-BASIS-2026` (`10.5281/zenodo.21211414`), `Cleaned 10-min SCADA` (`10.5281/zenodo.23646100`), and `CARE to Compare` (`10.5281/zenodo.10958774` / `10.5281/zenodo.15846963`) under `SEED = 42`, alongside an on-premise PLC Edge AI bridge (`Siemens SIMATIC Industrial Edge`, `Rockwell FactoryTalk AI`, `Schneider EcoStruxure Edge`).

---

## 5-Stage Mathematical Formulation & Closed-Form VJP / Bounds `[PLANNED]`

1. **Stage 1 — $\mathcal{L}_{\text{spec}}$ (1D Semiclassical Schrödinger / OD-SCSA):**
   - Operator: $H_h = -h^2 \Delta + V$ with $V_i = -x_i$; Sturm sequence counts negative bound states and extracts semiclassical energy invariant $I_h = h \sum_i \sqrt{\max(0, x_i)}$.
   - Error Bound: Semiclassical $O(h)$ / $4h$ SCSA spatial bandwidth and Weyl asymptotic eigenvalue counting bound.
2. **Stage 2 — $\mathcal{S}_{\text{sch}}$ (Sheaf-Schrödinger + $L_1$-Sheaf / Theil-Sen):**
   - Diffusion: $x^{t+1} = x^t - \Delta t L_{\mathcal{F}} x^t$ with $L_1$-sheaf total variation $\sum_{e=(u,v)} w_e |x_u - x_v|$ and median edge discrepancy.
   - Robustness Bounds: $29.29\%$ ($1 - 1/\sqrt{2}$) Theil-Sen slope breakdown point and up to $50\%$ node-wise median breakdown resistance.
3. **Stage 3 — $\mathcal{G}_{\text{SPS}}$ (Matrix-Free SEM–PCA–Sheaf + Woodbury-SEM):**
   - MatVec: $(D + B B^\top + \lambda L_{\mathcal{F}}) x$ without materializing dense $p \times p$ matrices.
   - Woodbury-SEM Exactness: $(D + U U^\top)^{-1} b = D^{-1} b - D^{-1} U (I_k + U^\top D^{-1} U)^{-1} U^\top D^{-1} b$ solved via Pure-Rust Cholesky in $O(p k^2 + k^3)$ (Roofline–IO crossover favors matrix-free over dense $O(p^3)$ when $k \ll p$).
4. **Stage 4 — $\mathcal{C}_{\text{ACI}}$ (Born-Weibull + Online ACI + Rank $e$-Process + FP Spectral Gap):**
   - Born-Weibull tail scoring, Online ACI $\alpha_{t+1} = \text{clip}(\alpha_t + \gamma(\alpha - \text{err}_t), 10^{-4}, 0.999)$, anytime-valid Rank $e$-Process $M_t = \prod_{s \le t} (1 + \lambda (u_s - 0.5))$, Chatterjee $\xi_n / T_n$ (monotone-invariance & $\pi_s^2$ asymptotic variance bound $2/5$), and Fokker-Planck spectral gap $1 - |\lambda_2|$.
5. **Stage 5 — $\Pi_{\text{cons}}$ (Exact Conservation Projection & Closed-Form VJP):**
   - Projection: $\Pi_{\text{cons}}(x) = \arg\min_{y \in [l, u]^n, \sum y_i = c} \frac{1}{2}\|y - x\|_2^2$ via exact bisection water-filling.
   - Closed-Form VJP: On the active free set $\mathcal{A} = \{i : l < y_i < u\}$, $\frac{\partial y}{\partial x} = I_{\mathcal{A}} - \frac{1}{|\mathcal{A}|} \mathbf{1}_{\mathcal{A}} \mathbf{1}_{\mathcal{A}}^\top$.

---

## Industrial PLC Edge AI Add-On (`icso-plc-bridge`)
- `[IMPLEMENTED]` `PlcStreamSimulator` & `EdgeAiClosedLoopBridge` (offline/on-premise closed-loop with `RankEProcess` safety fallback)
- `[WIP]` Zero-Copy `#![no_std]` wire codecs: `ModbusTcpCodec` (45-byte MBAP FC `0x10`) and `ProfinetFrameCodec` (38-byte RT cyclic `0x8000..=0xBBFF`)
- `[PLANNED]` `VendorHardwareDriver` live connectors for Siemens SIMATIC Industrial Edge, Rockwell FactoryTalk AI, and Schneider EcoStruxure Edge

---

## Theorem / Proof Checklist `[PLANNED]`
- [ ] **Theorem 1 (Ville's Inequality):** $\mathbb{P}_0(\exists t \ge 1 : M_t \ge 1/\alpha) \le \alpha$ for `RankEProcess` (empirical unit test passes in `icso-stats`).
- [ ] **Theorem 2 (Chatterjee $\xi_n$ Monotone Invariance & $T_n$ Null Limit):** $\xi_n \to 1$ for noiseless functional $Y = f(X)$, $\sqrt{n}\xi_n / \sqrt{2/5} \xrightarrow{d} \mathcal{N}(0, 1)$ under independence.
- [ ] **Theorem 3 (Theil-Sen $29.29\%$ & Spatial Median $50\%$ Breakdown):** Verified empirically under $30\%$ outlier corruption in `icso-stats`.
- [ ] **Theorem 4 (Woodbury-SEM Exactness & Stage-5 Conservation):** Exact dense equivalence and $\sum y_i = c$ verified in `icso-op`.

---

## 5-Axis Evaluation & 6-Variant Ablation Tables

### Observed Real-World Head-to-Head Results (`SEED = 42`, Polars Zero-Pandas, Isolated Subprocess) `[IMPLEMENTED]`
*(Note: `ngboost`, `vanilla_transformer`, `patchtst`, and `tft` remain `[PLANNED / SKIPPED - MISSING ARTIFACT]` until installed.)*

| Model / Variant | Status | Dataset (`Read-Only`) | `fit_ms` | `infer_p50_ms` | `infer_p99_ms` | `Peak RSS (MiB)` (`<= 150.0`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `RED-BASIS-2026` | `0.0` | `0.0049` | `0.0060` | `82.203` (`PASS`) |
| `xgboost` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `170.250` | `0.2958` | `1.4254` | `179.281` (`> 150`) |
| `lightgbm` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `241.363` | `0.6200` | `1.3800` | `182.676` (`> 150`) |
| `catboost` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `269.560` | `0.4987` | `0.7095` | `138.430` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `Cleaned SCADA (edp.csv)` | `0.0` | `0.0088` | `0.0656` | `82.973` (`PASS`) |
| `xgboost` | `[IMPLEMENTED]` | `Cleaned SCADA (edp.csv)` | `36.765` | `0.2877` | `2.4978` | `191.137` (`> 150`) |
| `lightgbm` | `[IMPLEMENTED]` | `Cleaned SCADA (edp.csv)` | `70.350` | `0.5507` | `2.7271` | `194.043` (`> 150`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `Cleaned SCADA (kelmarsh.csv)` | `0.0` | `0.0064` | `0.0498` | `67.457` (`PASS`) |
| `xgboost` | `[IMPLEMENTED]` | `Cleaned SCADA (kelmarsh.csv)` | `47.036` | `0.2940` | `1.4967` | `187.793` (`> 150`) |
| `lightgbm` | `[IMPLEMENTED]` | `Cleaned SCADA (kelmarsh.csv)` | `116.981` | `0.7787` | `2.2210` | `190.215` (`> 150`) |
| `catboost` | `[IMPLEMENTED]` | `Cleaned SCADA (kelmarsh.csv)` | `188.455` | `0.5499` | `1.5087` | `144.309` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `Cleaned SCADA (penmanshiel.csv)` | `0.0` | `0.0101` | `0.0121` | `72.492` (`PASS`) |
| `xgboost` | `[IMPLEMENTED]` | `Cleaned SCADA (penmanshiel.csv)` | `47.735` | `0.2927` | `1.6449` | `190.191` (`> 150`) |
| `lightgbm` | `[IMPLEMENTED]` | `Cleaned SCADA (penmanshiel.csv)` | `165.267` | `0.5376` | `1.8199` | `192.957` (`> 150`) |
| `catboost` | `[IMPLEMENTED]` | `Cleaned SCADA (penmanshiel.csv)` | `114.243` | `0.5456` | `1.9253` | `146.211` (`PASS`) |
| `icso_wo_stage1` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `0.0` | `0.0017` | `0.0032` | `84.074` (`PASS`) |
| `icso_wo_stage2` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `0.0` | `0.0100` | `0.0120` | `86.375` (`PASS`) |
| `icso_wo_stage3` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `0.0` | `0.0133` | `0.0151` | `85.875` (`PASS`) |
| `icso_wo_stage4` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `0.0` | `0.0049` | `0.0060` | `88.340` (`PASS`) |
| `icso_wo_stage5` | `[IMPLEMENTED]` | `RED-BASIS-2026` | `0.0` | `0.0038` | `0.0289` | `85.742` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `SMARTEOLE (ds1_smarteole_scada.parquet)` | `0.0` | `0.0062` | `0.0072` | `70.848` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `customer_features` | `0.0` | `0.0071` | `0.0372` | `59.918` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `CAIR-CVD-2025` | `0.0` | `0.0063` | `0.0072` | `58.883` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `EcoIrrigate` | `0.0` | `0.0049` | `0.0064` | `58.090` (`PASS`) |
| `icso` (`icso_full`) | `[IMPLEMENTED]` | `Samen Meten Wildfire` | `0.0` | `0.0053` | `0.0359` | `69.203` (`PASS`) |
| `ngboost` | `[PLANNED]` | `RED-BASIS-2026` / `SCADA` | `TBD` | `TBD` | `TBD` | `TBD` |
| `vanilla_transformer` / `patchtst` / `tft` | `[PLANNED]` | `RED-BASIS-2026` / `SCADA` | `TBD` | `TBD` | `TBD` | `TBD` |

### Observed Roofline-IO Matrix-Free Woodbury-SEM vs Dense `np.linalg.solve` (`SEED = 42`, `k = 8`, Isolated Subprocess) `[IMPLEMENTED]`

| Matrix Dim $n$ | Mode | `p50_ms` | `p99_ms` | `Peak RSS (MiB)` | `OI Dense / SPS` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `64` | `dense` (`np.linalg.solve`) | `0.0440` | `0.0996` | `27.906` | `5.333 / 1.5` |
| `64` | `icso` (`woodbury_solve`) | `0.0072` | `0.0082` | `28.168` | `5.333 / 1.5` |
| `256` | `dense` (`np.linalg.solve`) | `0.6893` | `1.4690` | `30.598` | `21.333 / 1.5` |
| `256` | `icso` (`woodbury_solve`) | `0.0201` | `0.0369` | `28.113` | `21.333 / 1.5` |
| `1024` | `dense` (`np.linalg.solve`) | `30.6444` | `219.8158` | `56.949` | `85.333 / 1.5` |
| `1024` | `icso` (`woodbury_solve`) | `0.1150` | `0.8856` | `28.156` | `85.333 / 1.5` |

---

## Anti-Math-Washing & Limitations
- **Scope Boundary:** ICSO is engineered for structured physical/causal sensor graphs and time-series streams; it is not a replacement for foundation LLMs on unstructured text/vision.
- **No Fabricated Numbers:** All external baseline metrics and real-dataset accuracy scores are explicitly marked `[PLANNED]` until executed in a full benchmark environment.
- **Hardware Drivers:** Live vendor PLC connectors (`VendorHardwareDriver`) remain `[PLANNED]`; only offline closed-loop simulation (`[IMPLEMENTED]`) and `#![no_std]` wire codecs (`[WIP]`) are present in `v0.1.0`.
