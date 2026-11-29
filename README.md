# PINN Lab

> **Live Demo:** [https://pinn-lab-studio.netlify.app](https://pinn-lab-studio.netlify.app)

Modular **Physics-Informed Neural Network (PINN)** research engine & interactive visual essay studio — built to turn academic PDE papers into reproducible inverse-problem benchmarks and 3Blue1Brown / Distill-style interactive web explanations.

---

## Architecture

PINN Lab cleanly decouples heavy PyTorch training from 60 FPS browser visualization through a versioned **JSON + Float32 Binary** data contract (`contracts/experiment.ts` ↔ `engine/pinn_lab/core/schema.py`):

```text
PINN/
├── engine/                 # Python PyTorch PINN engine (CUDA / Intel XPU / CPU)
│   ├── pinn_lab/core/      # Reusable MLP, Adam + L-BFGS trainer, exporter, Pydantic schema
│   ├── pinn_lab/modules/   # Pluggable paper modules (m01_heat_1d, ...)
│   └── run_experiment.py   # CLI runner exporting static UI bundles
├── contracts/              # Shared TypeScript data contract
├── web/                    # React + TypeScript + Vite + Tailwind v4 + KaTeX + Canvas
│   ├── public/experiments/ # Precomputed JSON metadata + Float32 binary fields
│   └── src/essay/          # 8-chapter interactive visual essay (← / → keyboard navigation)
├── archive/v1-cockpit/     # Preserved v1 multi-panel studio cockpit (also tagged `v1-cockpit`)
└── netlify.toml            # Zero-config static deployment for Netlify
```

---

## Module 01 — 1D Inverse Heat Transfer (Dual Neumann BCs)

Based on **Billah, Khan, Liu & Dutta (2023)**, *"Physics-informed deep neural network for inverse heat transfer problems in materials"*, *Materials Today Communications* 35, 106336.

- **Physics:** 1 m aluminum plane wall ($T_0 = 0^\circ\text{C}$, $k = 237\text{ W/(m}\cdot\text{K)}$) subjected to an unknown left-wall heat flux $q_w = 10{,}000\text{ W/m}^2$ and an adiabatic right boundary ($\partial T/\partial x|_{x=L} = 0$).
- **Inverse Task:** Simultaneously predict the full spatio-temporal temperature field $\hat{T}(x, t)$ and recover unknown thermal diffusivity ($\alpha = 9.868 \times 10^{-5}\text{ m}^2/\text{s}$) and heat flux ($q_w$) from sparse (and up to 10% noisy) interior sensor readings.

### Benchmark Results (Laptop CPU vs. Paper Table 1)

| Scenario | Optimizer | Wall Time | Field $L_2$ | $\hat{\alpha}$ Error | $\hat{q}_w$ Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Paper Baseline** (Billah et al. Table 1, 0% noise) | 3,000,000 raw Adam | 11.12 h | — | 0.27% | 0.11% |
| `clean_adam_lbfgs` (0% noise, Fourier-normalized) | Adam (2000) + L-BFGS (800) | **64.3 s** | **0.72%** | **0.10%** | **0.26%** |
| `noisy10_adam_lbfgs` (10% Gaussian noise) | Adam (2000) + L-BFGS (800) | **42.2 s** | **1.00%** | **0.14%** | **0.30%** |
| `clean_adam_only` (0% noise, equal step budget) | Pure Adam (2800) | 57.7 s | 4.03% | 9.00% | 9.89% |
| `unnormalized_adam` (raw physical units) | Pure Adam (2800) | 35.7 s | 20.77% | 109.42% | 50.01% |
| `sensor_stress_right_half` (sensors only in $[0.5, 1.0]\text{ m}$) | Adam (2000) + L-BFGS (800) | 40.1 s | 5.96% | 8.69% | 11.48% |

---

## Interactive Visual Essay (8 Chapters)

1. **Heat Equation Intuition** — Live 60 FPS Crank-Nicolson 1D thermal wall with $\alpha$ and $q_w$ sliders.
2. **Real-World Inverse Problem** — Sparse 10% noisy sensors vs. an untrained network.
3. **MLP Architecture & Forward Pass** — Animated signal flow, `tanh` vs. `ReLU` ($\text{ReLU}''=0$), and PyTorch code.
4. **AutoDiff → Composite Loss → Backprop** — Animated computational graph with `create_graph=True` PyTorch walkthrough.
5. **Physics Policing** — Play/scrub the PINN bending through 10% Gaussian noise to fit the exact solution.
6. **Inverse Parameter Discovery** — Live convergence of $\hat{\alpha}$ and $\hat{q}_w$ locking onto ground truth at the `L-BFGS` handoff.
7. **2D Error Contour & $\log_{10}$ Loss** — Spatio-temporal error map (Paper Fig. 5) and multi-component loss drop.
8. **Why Is It So Fast?** — Interactive comparison of Fourier normalization, raw-unit collapse, and right-half sensor stress testing.

---

## Local Development

### 1. Run the Frontend (Interactive Essay)
```bash
cd web
npm install
npm run dev
```

### 2. Re-run PINN Experiments & Analytical Tests (Python)
```bash
cd engine
uv sync --extra dev --python 3.12
uv run python -m pytest -v
uv run python run_experiment.py --module m01_heat_1d
```

---

## Releases / Tags
- `v1-cockpit` — Multi-panel Obsidian Studio cockpit (`Paper & Pipeline`, `Live Physics`, `PINN Inspector`).
- `v2-visual-essay` — Minimal 3Blue1Brown / Distill-style interactive visual essay.
