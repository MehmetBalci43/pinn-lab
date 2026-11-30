"""Beyond Billah et al. (2023): Dual-Network Continuous Inverse q_w(t) + Adaptive Weighting.

In Billah et al. (2023) Case IIb (sinusoidal boundary flux), the authors dropped L_PDE
and trained separate networks at 9 discrete timestamps. Here we solve the TRUE continuous
inverse problem with two coupled neural networks:
  1) T_theta(x_hat, t_hat) -> T_hat(x, t)
  2) q_phi(t_hat)          -> q_hat(t)   (continuous unknown boundary flux function!)
while keeping L_PDE, L_LBC, L_RBC, L_IC active, jointly recovering alpha and q_w(t)
using Wang et al. (2021) gradient-norm adaptive loss weighting + L-BFGS refinement.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn

from pinn_lab.core.network import MLP
from .analytical import AluminumWallParams, sinusoidal_flux_exact

torch.set_num_threads(4)  # keep a thin laptop cool: never use all cores


def _grad_norm(loss: torch.Tensor, params: list[nn.Parameter]) -> float:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = 0.0
    for g in grads:
        if g is not None:
            total += float(torch.sum(g.detach() ** 2).cpu())
    return float(np.sqrt(total) + 1e-12)


def run_dual_net_sinusoidal(
    output_path: Path,
    adam_steps: int = 2000,
    lbfgs_steps: int = 500,
    seed: int = 42,
) -> dict:
    """Train coupled (T_theta, q_phi) PINN to recover continuous sinusoidal q_w(t) & alpha."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    w = AluminumWallParams()
    q0_true = 15000.0
    q1_true = 10000.0
    t_max = 1600.0  # One full sinusoidal period (Billah et al. Case IIb)
    omega = 2.0 * np.pi / t_max
    T_ref = 30.0
    dtype = torch.float64

    net_T = MLP([2, 24, 24, 24, 24, 1], activation="tanh").to(dtype=dtype)
    net_q = MLP([1, 16, 16, 1], activation="tanh").to(dtype=dtype)

    init_alpha = 6.0e-5
    p_fo = nn.Parameter(torch.tensor(init_alpha * t_max / (w.L**2), dtype=dtype))

    # Sparse interior sensors (20 locations x 60 timestamps = 1200 pts, 5% Gaussian noise)
    xs = np.linspace(0.05, 0.95, 20)
    ts = np.linspace(20.0, t_max, 60)
    SX, ST = np.meshgrid(xs, ts)
    sx_f, st_f = SX.ravel(), ST.ravel()
    T_exact_s = sinusoidal_flux_exact(
        sx_f, st_f, alpha=w.alpha, k=w.k, q0=q0_true, q1=q1_true, omega=omega, L=w.L
    )
    sigma = 0.05 * np.std(T_exact_s)
    T_obs_s = T_exact_s + rng.normal(0.0, sigma, size=T_exact_s.shape)

    x_data = torch.tensor((sx_f / w.L)[:, None], dtype=dtype)
    t_data = torch.tensor((st_f / t_max)[:, None], dtype=dtype)
    T_data = torch.tensor((T_obs_s / T_ref)[:, None], dtype=dtype)

    x_col = torch.tensor(rng.uniform(0.0, 1.0, (1400, 1)), dtype=dtype, requires_grad=True)
    t_col = torch.tensor(rng.uniform(0.01, 1.0, (1400, 1)), dtype=dtype, requires_grad=True)

    t_bc = torch.tensor(np.linspace(0.01, 1.0, 140)[:, None], dtype=dtype)
    x_lbc = torch.zeros_like(t_bc, requires_grad=True)
    x_rbc = torch.ones_like(t_bc, requires_grad=True)

    x_ic = torch.tensor(np.linspace(0.0, 1.0, 80)[:, None], dtype=dtype)
    t_ic = torch.zeros_like(x_ic)

    t_eval = np.linspace(0.0, t_max, 81)
    q_true_eval = q0_true + q1_true * np.sin(omega * t_eval)
    t_eval_tensor = torch.tensor((t_eval / t_max)[:, None], dtype=dtype)

    ev_x = np.linspace(0.0, w.L, 41)
    ev_t = np.linspace(0.0, t_max, 41)
    EX, ET = np.meshgrid(ev_x, ev_t)
    T_exact_grid = sinusoidal_flux_exact(
        EX, ET, alpha=w.alpha, k=w.k, q0=q0_true, q1=q1_true, omega=omega, L=w.L
    )
    ev_in = torch.tensor(np.column_stack([EX.ravel() / w.L, ET.ravel() / t_max]), dtype=dtype)

    w_data = 10.0
    w_pde = 10.0
    w_lbc = 1.0
    w_rbc = 1.0
    w_ic = 1.0

    def compute_losses() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        T_p = net_T(torch.cat([x_data, t_data], dim=1))
        l_data = torch.mean((T_p - T_data) ** 2)

        T_c = net_T(torch.cat([x_col, t_col], dim=1))
        ones = torch.ones_like(T_c)
        dT_dt = torch.autograd.grad(T_c, t_col, grad_outputs=ones, create_graph=True)[0]
        dT_dx = torch.autograd.grad(T_c, x_col, grad_outputs=ones, create_graph=True)[0]
        d2T_dx2 = torch.autograd.grad(dT_dx, x_col, grad_outputs=ones, create_graph=True)[0]
        l_pde = torch.mean((dT_dt - p_fo * d2T_dx2) ** 2)

        T_l = net_T(torch.cat([x_lbc, t_bc], dim=1))
        dT_dx_l = torch.autograd.grad(T_l, x_lbc, grad_outputs=torch.ones_like(T_l), create_graph=True)[0]
        q_hat_pred = net_q(t_bc)
        l_lbc = torch.mean((dT_dx_l + q_hat_pred) ** 2)

        T_r = net_T(torch.cat([x_rbc, t_bc], dim=1))
        dT_dx_r = torch.autograd.grad(T_r, x_rbc, grad_outputs=torch.ones_like(T_r), create_graph=True)[0]
        l_rbc = torch.mean(dT_dx_r**2)

        T_0 = net_T(torch.cat([x_ic, t_ic], dim=1))
        l_ic = torch.mean(T_0**2)

        tot = w_data * l_data + w_pde * l_pde + w_lbc * l_lbc + w_rbc * l_rbc + w_ic * l_ic
        return tot, {"data": l_data, "pde": l_pde, "lbc": l_lbc, "rbc": l_rbc, "ic": l_ic}

    all_params = list(net_T.parameters()) + list(net_q.parameters()) + [p_fo]
    net_T_params = list(net_T.parameters())

    snapshots = []
    weight_history = {"steps": [], "w_pde": [], "w_lbc": []}
    t_start = time.perf_counter()

    def record_snap(step: int, phase_name: str, loss_val: float) -> None:
        with torch.no_grad():
            q_pred = net_q(t_eval_tensor).cpu().numpy().ravel() * (w.k * T_ref / w.L)
            alpha_est = float(p_fo.detach().cpu()) * (w.L**2) / t_max
            q_l2 = float(np.linalg.norm(q_pred - q_true_eval) / (np.linalg.norm(q_true_eval) + 1e-12))
        snapshots.append(
            {
                "step": step,
                "phase": phase_name,
                "elapsed_sec": round(time.perf_counter() - t_start, 2),
                "loss": float(loss_val),
                "alpha": alpha_est,
                "q_l2_error_pct": round(q_l2 * 100.0, 2),
                "q_pred": [round(float(v), 1) for v in q_pred],
            }
        )

    l0, _ = compute_losses()
    record_snap(0, "adam", float(l0.detach().cpu()))

    opt = torch.optim.Adam(all_params, lr=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=3e-4)
    snap_steps = set(np.linspace(0, adam_steps, 18, dtype=int).tolist())

    for step in range(1, adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        tot, comps = compute_losses()

        if step % 100 == 0 and step < adam_steps:
            g_data = _grad_norm(w_data * comps["data"], net_T_params)
            g_pde = _grad_norm(comps["pde"], net_T_params)
            g_lbc = _grad_norm(comps["lbc"], net_T_params)
            w_pde = float(np.clip(0.85 * w_pde + 0.15 * (g_data / g_pde), 1.0, 40.0))
            w_lbc = float(np.clip(0.85 * w_lbc + 0.15 * (g_data / g_lbc), 0.5, 20.0))
            weight_history["steps"].append(step)
            weight_history["w_pde"].append(round(w_pde, 2))
            weight_history["w_lbc"].append(round(w_lbc, 2))

        tot.backward()
        opt.step()
        sched.step()

        if step in snap_steps:
            record_snap(step, "adam", float(tot.detach().cpu()))
        if step % 500 == 0 or step == adam_steps:
            a_cur = float(p_fo.detach().cpu()) * (w.L**2) / t_max
            print(
                f"[dual_net] Adam {step}/{adam_steps} | loss={float(tot.detach()):.3e} | "
                f"alpha={a_cur:.4g} | w_pde={w_pde:.1f}, w_lbc={w_lbc:.1f}",
                flush=True,
            )

    chunk_iter = 20
    num_chunks = lbfgs_steps // chunk_iter
    lbfgs = torch.optim.LBFGS(
        all_params,
        lr=1.0,
        max_iter=chunk_iter,
        max_eval=int(chunk_iter * 1.5),
        history_size=50,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    for ci in range(1, num_chunks + 1):
        state: dict[str, float] = {}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            tot_v, _ = compute_losses()
            tot_v.backward()
            state["loss"] = float(tot_v.detach().cpu())
            return tot_v

        lbfgs.step(closure)
        g_step = adam_steps + ci * chunk_iter
        if ci % 2 == 0 or ci == num_chunks:
            record_snap(g_step, "lbfgs", state["loss"])
        if ci % 5 == 0 or ci == num_chunks:
            a_cur = float(p_fo.detach().cpu()) * (w.L**2) / t_max
            print(
                f"[dual_net] L-BFGS {ci * chunk_iter}/{lbfgs_steps} | loss={state['loss']:.3e} | alpha={a_cur:.4g}",
                flush=True,
            )

    with torch.no_grad():
        T_pred_grid = net_T(ev_in).cpu().numpy().reshape(41, 41) * T_ref
        field_l2 = float(
            np.linalg.norm(T_pred_grid - T_exact_grid) / (np.linalg.norm(T_exact_grid) + 1e-12)
        )

    final_snap = snapshots[-1]
    alpha_err = abs(final_snap["alpha"] - w.alpha) / w.alpha * 100.0
    wall_sec = round(time.perf_counter() - t_start, 2)

    payload = {
        "title": "Dual-Network Continuous Inverse q_w(t) + α (Adaptive λ)",
        "wall_sec": wall_sec,
        "alpha_true": w.alpha,
        "alpha_pred": final_snap["alpha"],
        "alpha_error_pct": round(alpha_err, 2),
        "q_l2_error_pct": final_snap["q_l2_error_pct"],
        "field_l2_error_pct": round(field_l2 * 100.0, 2),
        "noise_pct": 5.0,
        "t_values": [round(float(v), 1) for v in t_eval],
        "q_true": [round(float(v), 1) for v in q_true_eval],
        "weight_history": weight_history,
        "snapshots": snapshots,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"  -> Dual-Net Done in {wall_sec}s | α_err={alpha_err:.2f}% | "
        f"q(t)_L2={final_snap['q_l2_error_pct']:.2f}% | T_L2={field_l2*100:.2f}%",
        flush=True,
    )
    return payload
