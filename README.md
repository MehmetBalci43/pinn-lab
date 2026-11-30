# PINN Lab

> **Live Demo:** [https://pinn-lab-studio.netlify.app](https://pinn-lab-studio.netlify.app)

Modular **Physics-Informed Neural Network (PINN)** research engine & interactive visual essay studio — built to turn academic PDE papers into reproducible inverse-problem benchmarks and 3Blue1Brown / Distill-style interactive web explanations (with **English / Turkish** language toggle, collapsible PyTorch code, and mathematical deep-dives).

---

## Architecture

PINN Lab cleanly decouples heavy PyTorch training from 60 FPS browser visualization through a versioned **JSON + Float32 Binary** data contract (`contracts/experiment.ts` ↔ `engine/pinn_lab/core/schema.py`):

```text
PINN/
├── engine/                       # Python PyTorch PINN engine (CUDA / Intel XPU / CPU)
│   ├── pinn_lab/core/            # Reusable MLP, Adam + L-BFGS trainer, exporter, Pydantic schema
│   ├── pinn_lab/modules/
│   │   ├── m01_heat_1d/          # 1D Inverse Heat Transfer (constant + dual-net sinusoidal flux)
│   │   └── m02_heat_2d/          # 2D Unsteady Heat Diffusion inverse PINN
│   └── run_experiment.py         # CLI runner exporting static UI bundles
├── contracts/                    # Shared TypeScript data contract
├── web/                          # React + TypeScript + Vite + Tailwind v4 + KaTeX + Canvas
│   ├── public/experiments/       # Precomputed JSON metadata, Float32 fields & live MLP weights
│   └── src/
│       ├── essay/                # Module 01: 10-chapter interactive visual essay (EN / TR)
│       └── modules/m02-heat-2d/  # Module 02: 3-chapter 2D heat diffusion visual essay
├── archive/v1-cockpit/           # Preserved v1 multi-panel studio cockpit (also tagged `v1-cockpit`)
└── netlify.toml                  # Static deployment config for Netlify
```

---

## Module 01 — 1D Inverse Heat Transfer (Dual Neumann BCs)

Based on **Billah, Khan, Liu & Dutta (2023)**, *"Physics-informed deep neural network for inverse heat transfer problems in materials"*, *Materials Today Communications* 35, 106336.

- **Physics:** 1 m aluminum plane wall ($T_0 = 0^\circ\text{C}$, $k = 237\text{ W/(m}\cdot\text{K)}$) subjected to an unknown left-wall heat flux $q_w$ and an adiabatic right boundary ($\partial T/\partial x|_{x=L} = 0$).
- **Inverse Task:** Simultaneously predict the full spatio-temporal temperature field $\hat{T}(x, t)$ and recover unknown thermal diffusivity ($\alpha = 9.868 \times 10^{-5}\text{ m}^2/\text{s}$) and heat flux ($q_w$) from sparse (and up to 10% noisy) interior sensor readings.
- **Analytical Verification:** Exact Green's function solutions accelerated via closed-form Bernoulli cosine summation (including a corrected $n=0$ term for Paper Eq. 13) and cross-checked against an independent Crank-Nicolson FDM solver (`pytest` suite).

### Benchmark Results — Constant Flux (Laptop CPU vs. Paper Table 1)

| Scenario | Optimizer | Wall Time | Field $L_2$ | $\hat{\alpha}$ Error | $\hat{q}_w$ Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Paper Baseline** (Billah et al. Table 1, 0% noise) | 3,000,000 raw Adam | 11.12 h | — | 0.27% | 0.11% |
| `clean_adam_lbfgs` (0% noise, Fourier-normalized) | Adam (2000) + L-BFGS (800) | **64.3 s** | **0.72%** | **0.10%** | **0.26%** |
| `noisy10_adam_lbfgs` (10% Gaussian noise) | Adam (2000) + L-BFGS (800) | **42.2 s** | **1.00%** | **0.14%** | **0.30%** |
| `clean_adam_only` (0% noise, equal step budget) | Pure Adam (2800) | 57.7 s | 4.03% | 9.00% | 9.89% |
| `unnormalized_adam` (raw physical units) | Pure Adam (2800) | 35.7 s | 20.77% | 109.42% | 50.01% |
| `sensor_stress_right_half` (sensors only in $[0.5, 1.0]\text{ m}$) | Adam (2000) + L-BFGS (800) | 40.1 s | 5.96% | 8.69% | 11.48% |
| `pure_nn_no_physics` ($\lambda_{\text{PDE}} = \lambda_{\text{BC}} = 0$, 10% noise) | Adam (2000) + L-BFGS (800) | 18.4 s | 5.57% | 49.33% *(frozen)* | 50.00% *(frozen)* |

### Time-Varying Sinusoidal Heat Flux — Coupled Dual-Network (`dual_net.py`)

For Case IIb ($q_w(t) = 15{,}000 + 10{,}000\sin(\omega t)\text{ W/m}^2$), instead of dropping the PDE loss and solving discrete timestamps, PINN Lab couples a temperature network $T_\theta(x, t)$ with a dedicated boundary flux network $q_\phi(t)$ while keeping $\mathcal{L}_{\text{PDE}}$ active:

| Scenario | Optimizer | Wall Time | $T(x,t)$ $L_2$ | $\hat{\alpha}$ Error | $q_w(t)$ $L_2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `dual_net_sinusoidal` (coupled $T_\theta + q_\phi$, 0% noise) | Adam (3000) + L-BFGS (1200) | **55.0 s** | **1.64%** | **0.12%** | **8.17%** |

### Module 01 Interactive Visual Essay (10 Chapters)

1. **Heat Equation Intuition** — Live 60 FPS Crank-Nicolson 1D thermal wall with $\alpha$ and $q_w$ sliders.
2. **Real-World Inverse Problem** — Sparse 10% noisy sensors vs. an untrained network.
3. **MLP Architecture & Forward Pass** — Animated signal flow, `tanh` vs. `ReLU` ($\text{ReLU}'' = 0$), and PyTorch code.
4. **The PINN Training Loop** — Animated 4-stage computational diagram (`Neural Network → AutoDiff → Physics Informed Loss + Data → Optimization`).
5. **Live In-Browser AutoDiff & Residual Probe** — Real trained PyTorch weights running exact analytical forward-mode Jet differentiation ($\hat{T}, \partial_t\hat{T}, \partial_x\hat{T}, \partial_{xx}\hat{T}$) at any continuous $(x, t)$ point in `< 0.05 ms`.
6. **Physics Policing** — Interactive **Physics ON vs. OFF** ablation on 10% Gaussian noise with play/scrub timeline.
7. **Inverse Parameter Discovery** — Live convergence of $\hat{\alpha}$ and $\hat{q}_w$ locking onto ground truth at the `L-BFGS` handoff.
8. **2D Error Contour & $\log_{10}$ Loss** — Spatio-temporal error map (Paper Fig. 5) and multi-component loss drop.
9. **Why Is It So Fast?** — Interactive comparison of Fourier normalization, raw-unit collapse, and right-half sensor stress testing.
10. **Time-Varying Sinusoidal Heat Flux** — Coupled Dual-Network ($T_\theta(x,t)$ + $q_\phi(t)$) recovering an unknown oscillating boundary flux.

---

## Module 02 — 2D Unsteady Heat Diffusion

Extends the same PINN framework from 1D to a 2D square plate $(x, y) \in [0, 1]^2$ governed by $\partial_t T = \alpha (\partial_{xx} T + \partial_{yy} T)$ with an exact two-mode analytical solution and 36 noisy interior sensors (5% noise).

| Scenario | Optimizer | Wall Time | 2D Field $L_2$ | Max Abs Error | $\hat{\alpha}$ Error (true `0.05`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `inverse_2d` (36 sensors, 5% noise) | Adam (2000) + L-BFGS (600) | **38.3 s** | **1.09%** | 0.0385 | **0.20%** (`0.04990`) |

### Module 02 Interactive Visual Essay (3 Chapters)

1. **Live 2D Heat Plate** — 60 FPS $64 \times 64$ interactive thermal simulation (click/drag to inject hotspots, adjust $\alpha$).
2. **2D PINN Field Reconstruction** — Side-by-side Exact (+ 36 cyan sensors) vs. 2D PINN heatmaps with time scrubber.
3. **2D Inverse Discovery & Training Dynamics** — Toggleable $\hat{\alpha}$ convergence and $\log_{10}$ loss curves + 2D Laplacian PyTorch code.

---

## Local Development

### 1. Run the Frontend (Interactive Essay)
```bash
cd web
npm install
npm run dev
```

### 2. Run Analytical Tests & Re-train PINN Experiments (Python)
```bash
cd engine
uv sync --extra dev --python 3.12
uv run python -m pytest -v

# Module 01 (Constant flux presets, live browser weights, sinusoidal dual-net)
uv run python run_experiment.py --module m01_heat_1d
uv run python -m pinn_lab.modules.m01_heat_1d.export_live_weights
uv run python -m pinn_lab.modules.m01_heat_1d.dual_net

# Module 02 (2D unsteady heat diffusion)
uv run python -m pinn_lab.modules.m02_heat_2d.model
```

---

## Releases / Tags
- `v1-cockpit` — Multi-panel Obsidian Studio cockpit (`Paper & Pipeline`, `Live Physics`, `PINN Inspector`).
- `v2-visual-essay` — Minimal 3Blue1Brown / Distill-style interactive visual essay.
