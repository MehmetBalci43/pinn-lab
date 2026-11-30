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

## 5. Negative Result: Dual-Network q(t) Is Still Ill-Posed (Open Problem)

The committed run recovers alpha to 0.84% but q(t) only to 18.0% relative L2. Error is concentrated at the end of the window (t > 1400 s, more than half of the squared error): the predicted flux keeps decaying instead of rising again. This is expected for inverse heat conduction, where diffusion smooths the flux so late-time flux barely affects interior sensors.

Two follow-up attempts changed three things at once (two-period observation window, sensors nearer the heated wall, Wang et al. gradient-statistics weighting) and were both WORSE: q(t) L2 = 48.3% (max/mean ratio) and 42.4% (mean/mean ratio, weights capped at 60). In both, the adaptive weights saturated at their caps, so weighting alone is not the lever. Because the changes were not isolated, we cannot say which one hurt. Next step: change one factor at a time, and try smoothness regularization on q_phi and Tikhonov-style penalties.

