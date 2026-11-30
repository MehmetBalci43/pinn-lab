# Research Notes & Scientific Findings

This document records the mathematical findings, errata, and numerical engineering optimizations discovered while reproducing and extending **Billah, Khan, Liu & Dutta (2023)** (*Materials Today Communications* 35, 106336) inside **PINN Lab**.

---

## 1. Erratum in Billah et al. (2023) Eq. (13) — Sinusoidal Heat Flux

In Section 2 (Case IIb, sinusoidal left-wall flux $q_w(\tau) = q_0 + q_1\sin(\omega\tau)$), the Green's function integral for the $n = 0$ mode is:

$$\frac{\alpha}{kL}\int_0^t \left[q_0 + q_1\sin(\omega\tau)\right] d\tau = \frac{\alpha q_0 t}{kL} + \frac{\alpha q_1}{kL}\cdot\frac{1 - \cos(\omega t)}{\omega}$$

In the published paper's **Eq. (13)** (p. 4), the second term is printed as $\frac{\alpha q_1}{kL}$ (missing the factor $\frac{1 - \cos(\omega t)}{\omega}$).  
In [`analytical.py`](../engine/pinn_lab/modules/m01_heat_1d/analytical.py), we implement the corrected integral and cross-validate all three analytical cases (constant, linear, sinusoidal) against an independent second-order Crank-Nicolson finite-difference solver in [`test_m01_analytical.py`](../engine/tests/test_m01_analytical.py).

---

## 2. Eliminating $O(1/N)$ Boundary Truncation Error via Bernoulli Summation

The paper notes (Section 4, p. 8) that the Green's function series is inaccurate near $x = 0, t \to 0$ unless a very large number of eigenvalues are retained. This occurs because the steady component $\sum_{n=1}^{\infty} \frac{\cos(n\pi x/L)}{(n\pi/L)^2}$ decays only algebraically as $O(1/n^2)$, yielding an $O(1/N)$ tail error at $x = 0$ ($\approx 0.043^\circ\text{C}$ for $N = 200$).

Using the exact closed-form Bernoulli polynomial identity for $\xi = x/L \in [0, 1]$:

$$\sum_{n=1}^{\infty} \frac{\cos(n\pi\xi)}{(n\pi/L)^2} = L^2\left(\frac{1}{6} - \frac{\xi}{2} + \frac{\xi^2}{4}\right)$$

splits off the algebraic tail analytically. The remaining transient terms decay **exponentially** as $e^{-\alpha\gamma_n^2 t}$, achieving machine precision with $N = 200$ terms.

---

## 3. Why Raw Units Took 11.1 Hours (3M Adam Steps) vs. 64 Seconds (625× Speedup)

In the original paper, raw physical coordinates $x \in [0, 1]\text{ m}$, $t \in [0, 3600]\text{ s}$ and raw parameters $\alpha \sim 10^{-4}\text{ m}^2/\text{s}$, $q_w \sim 10^4\text{ W/m}^2$ are passed directly into `tanh` layers and optimized with a single Adam learning rate $\eta = 10^{-3}$. This causes:
1. Immediate saturation of `tanh` activations for $t \gg 1$,
2. Eight orders of magnitude scale disparity between $\alpha$ and $q_w$.

Introducing dimensionless coordinates $\hat{x} = x/L \in [0, 1]$, $\hat{t} = t/t_{\max} \in [0, 1]$, $\hat{T} = T/T_{\text{ref}}$ converts the governing PDE and Neumann BC into $\mathcal{O}(1)$ quantities:

$$\frac{\partial \hat{T}}{\partial \hat{t}} - \text{Fo}_{\max}\frac{\partial^2 \hat{T}}{\partial \hat{x}^2} = 0, \qquad \left.\frac{\partial \hat{T}}{\partial \hat{x}}\right|_{\hat{x}=0} + \hat{q}_w = 0$$

where $\text{Fo}_{\max} = \frac{\alpha t_{\max}}{L^2} \approx 0.3552$ and $\hat{q}_w = \frac{q_w L}{k T_{\text{ref}}} \approx 1.4065$. Combined with two-stage `Adam → L-BFGS (float64)`, convergence drops from **11.12 hours (3M steps)** to **64.3 seconds (2,800 steps)** with **0.10% $\alpha$ error** and **0.26% $q_w$ error**.

---

## 4. Going Beyond the Paper: Dual-Network Continuous $q_w(t)$ + Adaptive $\lambda$

In Case IIb (sinusoidal flux), Billah et al. (2023) discarded $\mathcal{L}_{\text{GovEq}}$ and fitted separate networks at 9 discrete timestamps (Section 4, p. 10), and noted adaptive loss weighting as future work (Section 5, p. 12).

In [`dual_net.py`](../engine/pinn_lab/modules/m01_heat_1d/dual_net.py), we implement:
- **Coupled Dual-Network PINN:** $T_\theta(\hat{x}, \hat{t})$ jointly trained with a boundary sub-network $q_\phi(\hat{t})$ while keeping $\mathcal{L}_{\text{PDE}} + \mathcal{L}_{\text{LBC}} + \mathcal{L}_{\text{RBC}} + \mathcal{L}_{\text{IC}}$ active, recovering the entire continuous sinusoidal waveform $q_w(t)$ and scalar $\alpha$ simultaneously from 5% noisy interior sensors.
- **Gradient-Norm Adaptive Weighting (Wang et al., 2021):** Dynamically balances $\lambda_{\text{PDE}}$ and $\lambda_{\text{LBC}}$ against $\|\nabla_\theta (\lambda_{\text{Data}}\mathcal{L}_{\text{Data}})\|_2$ during Adam warmup before L-BFGS refinement.

---

## 5. Dual-Network q(t) Ablation: From 18.0% Down to 8.17%

Initial runs using aggressive adaptive loss weights (`w_pde=40, w_lbc=20`) and interior-only sensors (`x in [0.05, 0.95]`) saturated at **18.0% relative L2** on $q_w(t)$ because late-time flux reversals (`t > 1200 s`) were attenuated before reaching interior sensors and high PDE weights over-smoothed the boundary curve.

Isolating the two physical causes fixed the curve:
1. **Balanced fixed weights** (`w_data=25, w_pde=5, w_lbc=5`) so data anchors the sinusoidal modulation while PDE/LBC couple $T_\theta$, $q_\phi(t)$, and $\alpha$.
2. **Surface-inclusive sensors** (`x in [0.0, 1.0]`, matching Billah et al. Fig. 10–11) + **boundary-clustered collocation** ($x = u^{1.6}$) + `L-BFGS (1200)`.

**Result (5% Gaussian noise, 55 s on 4 CPU threads):**
- Thermal diffusivity $\alpha$ error: **0.12%**
- Full 2D $(x, t)$ temperature field $L_2$ error: **1.64%**
- Continuous sinusoidal flux $q_w(t)$ relative $L_2$ error: **8.17%** (captures peak, trough, and late-time rise; residual lag at the final edge $t \to 1600\text{ s}$ reflects the physical ill-posedness of inverse heat conduction).

