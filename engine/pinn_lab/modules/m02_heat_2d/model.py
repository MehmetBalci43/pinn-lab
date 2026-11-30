"""Module 02: 2D Unsteady Heat Diffusion Inverse PINN.

PDE on unit square plate (x, y) in [0, 1]^2, t in [0, 1]:
    dT/dt = alpha * (d^2 T / dx^2 + d^2 T / dy^2)
    T = 0 on boundary dOmega

Multi-mode exact analytical solution:
    T(x, y, t) = sin(pi x) sin(pi y) exp(-2 pi^2 alpha t)
               + 0.55 sin(2 pi x) sin(pi y) exp(-5 pi^2 alpha t)

Inverse problem: From 36 sparse noisy 2D sensors (6x6 grid, 5% Gaussian noise),
reconstruct the full 2D spatio-temporal field T(x, y, t) and recover unknown alpha = 0.05.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn

from pinn_lab.core.exporter import BinaryFieldBuilder
from pinn_lab.core.network import MLP


def heat_2d_exact(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """Exact multi-mode analytical solution to the 2D Dirichlet heat equation."""
    pi = np.pi
    mode1 = np.sin(pi * x) * np.sin(pi * y) * np.exp(-2.0 * (pi**2) * alpha * t)
    mode2 = 0.55 * np.sin(2.0 * pi * x) * np.sin(pi * y) * np.exp(-5.0 * (pi**2) * alpha * t)
    return mode1 + mode2


def run_module_02_heat_2d(
    output_dir: Path,
    adam_steps: int = 1600,
    lbfgs_steps: int = 400,
    seed: int = 42,
) -> dict:
    """Train 2D Heat Inverse PINN and export `inverse_2d.json` + `fields_2d.bin`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    alpha_true = 0.05
    alpha_init = 0.015
    dtype = torch.float64

    net = MLP([3, 24, 24, 24, 24, 1], activation="tanh").to(dtype=dtype)
    p_alpha = nn.Parameter(torch.tensor(alpha_init, dtype=dtype))

    # 36 sparse noisy 2D sensors (6x6 interior grid) x 15 timestamps = 540 observations
    sx = np.linspace(0.14, 0.86, 6)
    sy = np.linspace(0.14, 0.86, 6)
    st = np.linspace(0.02, 0.98, 15)
    SX, SY, ST = np.meshgrid(sx, sy, st, indexing="ij")
    sx_f, sy_f, st_f = SX.ravel(), SY.ravel(), ST.ravel()

    T_exact_s = heat_2d_exact(sx_f, sy_f, st_f, alpha=alpha_true)
    sigma = 0.05 * np.std(T_exact_s)
    T_obs_s = T_exact_s + rng.normal(0.0, sigma, size=T_exact_s.shape)

    x_d = torch.tensor(sx_f[:, None], dtype=dtype)
    y_d = torch.tensor(sy_f[:, None], dtype=dtype)
    t_d = torch.tensor(st_f[:, None], dtype=dtype)
    T_d = torch.tensor(T_obs_s[:, None], dtype=dtype)

    # 2D interior collocation points
    n_col = 2000
    x_c = torch.tensor(rng.uniform(0.0, 1.0, (n_col, 1)), dtype=dtype, requires_grad=True)
    y_c = torch.tensor(rng.uniform(0.0, 1.0, (n_col, 1)), dtype=dtype, requires_grad=True)
    t_c = torch.tensor(rng.uniform(0.0, 1.0, (n_col, 1)), dtype=dtype, requires_grad=True)

    # Boundary points (4 edges of unit square, T = 0)
    n_b = 120
    tb = rng.uniform(0.0, 1.0, (n_b, 1))
    sb = rng.uniform(0.0, 1.0, (n_b, 1))
    zeros_b = np.zeros_like(sb)
    ones_b = np.ones_like(sb)
    xb_all = np.vstack([zeros_b, ones_b, sb, sb])
    yb_all = np.vstack([sb, sb, zeros_b, ones_b])
    tb_all = np.vstack([tb, tb, tb, tb])
    in_bc = torch.tensor(np.hstack([xb_all, yb_all, tb_all]), dtype=dtype)

    # Evaluation 3D grid (nt=21, ny=33, nx=33)
    nt_ev, ny_ev, nx_ev = 21, 33, 33
    ev_t = np.linspace(0.0, 1.0, nt_ev)
    ev_y = np.linspace(0.0, 1.0, ny_ev)
    ev_x = np.linspace(0.0, 1.0, nx_ev)
    ET, EY, EX = np.meshgrid(ev_t, ev_y, ev_x, indexing="ij")
    exact_3d = heat_2d_exact(EX, EY, ET, alpha=alpha_true)
    ev_in = torch.tensor(np.column_stack([EX.ravel(), EY.ravel(), ET.ravel()]), dtype=dtype)

    def compute_losses() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        T_p = net(torch.cat([x_d, y_d, t_d], dim=1))
        l_data = torch.mean((T_p - T_d) ** 2)

        T_col = net(torch.cat([x_c, y_c, t_c], dim=1))
        ones = torch.ones_like(T_col)
        dT_dt = torch.autograd.grad(T_col, t_c, grad_outputs=ones, create_graph=True)[0]
        dT_dx = torch.autograd.grad(T_col, x_c, grad_outputs=ones, create_graph=True)[0]
        d2T_dx2 = torch.autograd.grad(dT_dx, x_c, grad_outputs=ones, create_graph=True)[0]
        dT_dy = torch.autograd.grad(T_col, y_c, grad_outputs=ones, create_graph=True)[0]
        d2T_dy2 = torch.autograd.grad(dT_dy, y_c, grad_outputs=ones, create_graph=True)[0]

        f_pde = dT_dt - p_alpha * (d2T_dx2 + d2T_dy2)
        l_pde = torch.mean(f_pde**2)
        l_bc = torch.mean(net(in_bc) ** 2)

        tot = 10.0 * l_data + 2.0 * l_pde + 5.0 * l_bc
        return tot, {"data": l_data, "pde": l_pde, "bc": l_bc}

    params = list(net.parameters()) + [p_alpha]
    hist_steps: list[int] = []
    hist_phase: list[str] = []
    hist_alpha: list[float] = []
    hist_loss: list[float] = []

    t_start = time.perf_counter()

    def log_pt(step: int, ph: str, lv: float) -> None:
        hist_steps.append(step)
        hist_phase.append(ph)
        hist_alpha.append(round(float(p_alpha.detach().cpu()), 6))
        hist_loss.append(float(lv))

    l0, _ = compute_losses()
    log_pt(0, "adam", float(l0.detach().cpu()))

    opt = torch.optim.Adam(params, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=adam_steps, eta_min=3e-4)

    for step in range(1, adam_steps + 1):
        opt.zero_grad(set_to_none=True)
        tot, _ = compute_losses()
        tot.backward()
        opt.step()
        sched.step()

        if step % 50 == 0 or step == adam_steps:
            log_pt(step, "adam", float(tot.detach().cpu()))
        if step % 400 == 0 or step == adam_steps:
            print(
                f"[m02_heat_2d] Adam {step}/{adam_steps} | loss={float(tot.detach()):.3e} | "
                f"alpha={float(p_alpha.detach()):.5f}",
                flush=True,
            )

    chunk_iter = 20
    num_chunks = lbfgs_steps // chunk_iter
    lbfgs = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=chunk_iter,
        max_eval=int(chunk_iter * 1.5),
        history_size=50,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    for ci in range(1, num_chunks + 1):
        st_loss: dict[str, float] = {}

        def closure() -> torch.Tensor:
            lbfgs.zero_grad(set_to_none=True)
            tv, _ = compute_losses()
            tv.backward()
            st_loss["loss"] = float(tv.detach().cpu())
            return tv

        lbfgs.step(closure)
        log_pt(adam_steps + ci * chunk_iter, "lbfgs", st_loss["loss"])
        if ci % 5 == 0 or ci == num_chunks:
            print(
                f"[m02_heat_2d] L-BFGS {ci * chunk_iter}/{lbfgs_steps} | loss={st_loss['loss']:.3e} | "
                f"alpha={float(p_alpha.detach()):.5f}",
                flush=True,
            )

    with torch.no_grad():
        pred_3d = net(ev_in).cpu().numpy().reshape(nt_ev, ny_ev, nx_ev)

    l2_rel = float(np.linalg.norm(pred_3d - exact_3d) / (np.linalg.norm(exact_3d) + 1e-12))
    max_err = float(np.max(np.abs(pred_3d - exact_3d)))
    alpha_final = float(p_alpha.detach().cpu())
    alpha_err = abs(alpha_final - alpha_true) / alpha_true * 100.0
    wall_sec = round(time.perf_counter() - t_start, 2)

    builder = BinaryFieldBuilder()
    exact_slice = builder.append(exact_3d)
    pred_slice = builder.append(pred_3d)

    output_dir.mkdir(parents=True, exist_ok=True)
    bin_path = output_dir / "fields_2d.bin"
    builder.write(bin_path)

    # 36 unique sensor (x, y) coordinates for overlay
    S2X, S2Y = np.meshgrid(sx, sy, indexing="ij")
    payload = {
        "module_id": "m02_heat_2d",
        "title": "2D Unsteady Heat Diffusion Inverse PINN",
        "wall_sec": wall_sec,
        "noise_pct": 5.0,
        "num_sensors_spatial": 36,
        "sensor_xy": [
            [round(float(x), 3), round(float(y), 3)]
            for x, y in zip(S2X.ravel(), S2Y.ravel())
        ],
        "alpha_true": alpha_true,
        "alpha_init": alpha_init,
        "alpha_pred": round(alpha_final, 6),
        "alpha_error_pct": round(alpha_err, 2),
        "field_l2_error_pct": round(l2_rel * 100.0, 2),
        "max_abs_error": round(max_err, 4),
        "grid": {
            "nt": nt_ev,
            "ny": ny_ev,
            "nx": nx_ev,
            "t_values": [round(float(v), 3) for v in ev_t],
        },
        "history": {
            "steps": hist_steps,
            "phase": hist_phase,
            "alpha": hist_alpha,
            "loss": hist_loss,
        },
        "binary": {
            "filename": "fields_2d.bin",
            "total_floats": builder.total_floats,
            "exact_slice": exact_slice.model_dump(),
            "pred_slice": pred_slice.model_dump(),
        },
    }

    json_path = output_dir / "inverse_2d.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"  -> Module 02 Done in {wall_sec}s | α={alpha_final:.5f} (err {alpha_err:.2f}%) | "
        f"2D Field L2={l2_rel*100:.2f}% | bin={bin_path.stat().st_size/1024:.1f} KB",
        flush=True,
    )
    return payload
