"""Module 01 PINN model: 1D Inverse Heat Transfer (Billah et al., 2023).

Supports:
- Dimensionless (normalized) formulation via Fourier number Fo = alpha * t_max / L^2
  and dimensionless heat flux q_hat = q_w * L / (k * T_ref), OR raw unnormalized
  formulation matching the original paper for ablation comparisons.
- Optional Right Boundary Condition (adiabatic dT/dx|_{x=L} = 0) and Initial Condition
  (T(x, 0) = 0) losses for sensor-placement stress tests.
- Configurable Gaussian measurement noise and spatial sensor placement window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import numpy as np
import torch
import torch.nn as nn

from pinn_lab.core.device import device_description, resolve_dtype, select_device
from pinn_lab.core.network import MLP
from pinn_lab.core.problem import PINNProblem
from pinn_lab.core.schema import (
    AxisSpec,
    ExperimentBundle,
    FieldBinaryLayout,
    FieldSpec,
    InverseParamSpec,
    SensorDataset,
    TrainingSummary,
)
from pinn_lab.core.trainer import TrainResult
from .analytical import AluminumWallParams, constant_flux_exact


MODULE_META = {
    "module_id": "m01_heat_1d",
    "title": "1D Inverse Heat Transfer (Dual Neumann)",
    "paper_citation": (
        "Billah, M. M., Khan, A. I., Liu, J., & Dutta, P. (2023). "
        "Physics-informed deep neural network for inverse heat transfer problems in materials. "
        "Materials Today Communications, 35, 106336."
    ),
    "paper_doi": "10.1016/j.mtcomm.2023.106336",
    "pde_latex": (
        r"\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}, \quad "
        r"-k\left.\frac{\partial T}{\partial x}\right|_{x=0} = q_w, \quad "
        r"\left.\frac{\partial T}{\partial x}\right|_{x=L} = 0"
    ),
}


@dataclass
class Heat1DConfig:
    """Configuration for a Module 01 inverse heat transfer experiment."""

    experiment_id: str
    title: str
    subtitle: str
    description: str
    tags: dict[str, str | float | bool] = field(default_factory=dict)

    # Physics & domain
    wall: AluminumWallParams = field(default_factory=AluminumWallParams)
    T_ref: float = 30.0  # Characteristic temperature scale [°C] for normalization

    # Network & numerics
    hidden_layers: int = 4
    hidden_neurons: int = 20
    activation: str = "tanh"
    normalized: bool = True
    device: str = "cpu"
    dtype: str = "float64"
    seed: int = 42

    # Initial guesses for inverse parameters (deliberately offset from true values)
    init_alpha: float = 5.0e-5      # True: 9.868e-5 m^2/s
    init_q_w: float = 5000.0        # True: 10000 W/m^2

    # Sensor & collocation sampling
    noise_level_pct: float = 0.0
    sensor_x_range: tuple[float, float] = (0.05, 0.95)
    sensor_region_label: str = "Full wall [0.05m, 0.95m]"
    num_sensor_x: int = 20          # Fixed spatial sensor locations (as in paper Section 4)
    num_sensor_t: int = 110         # Temporal readings per sensor -> 2200 total points
    num_collocation: int = 1800
    num_bc_points: int = 160
    num_ic_points: int = 100

    # Loss weights
    w_data: float = 10.0
    w_pde: float = 10.0
    w_lbc: float = 1.0
    w_rbc: float = 1.0              # Adiabatic right boundary dT/dx|_{x=L} = 0
    w_ic: float = 1.0               # Initial condition T(x, 0) = 0

    # Evaluation grid for UI heatmaps & Epoch Player
    eval_nx: int = 51
    eval_nt: int = 61

    # Paper Table 1 reference values (optional)
    paper_alpha: float | None = None
    paper_q_w: float | None = None


class Heat1DInverseProblem(PINNProblem):
    """1D unsteady heat conduction inverse PINN (estimates T(x,t), alpha, and q_w)."""

    def __init__(self, cfg: Heat1DConfig) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.device = select_device(cfg.device)
        self.dtype = resolve_dtype(cfg.dtype, self.device)
        self.rng = np.random.default_rng(cfg.seed)

        # Neural network: (x, t) -> T
        layer_sizes = [2] + [cfg.hidden_neurons] * cfg.hidden_layers + [1]
        self.net = MLP(layer_sizes=layer_sizes, activation=cfg.activation).to(
            device=self.device, dtype=self.dtype
        )

        # Inverse trainable parameters
        w = cfg.wall
        if cfg.normalized:
            init_fo = cfg.init_alpha * w.t_max / (w.L**2)
            init_qhat = cfg.init_q_w * w.L / (w.k * cfg.T_ref)
            self.p_alpha = nn.Parameter(
                torch.tensor(init_fo, device=self.device, dtype=self.dtype)
            )
            self.p_qw = nn.Parameter(
                torch.tensor(init_qhat, device=self.device, dtype=self.dtype)
            )
        else:
            # Raw unnormalized parameters (matches paper's challenging scaling)
            self.p_alpha = nn.Parameter(
                torch.tensor(cfg.init_alpha, device=self.device, dtype=self.dtype)
            )
            self.p_qw = nn.Parameter(
                torch.tensor(cfg.init_q_w, device=self.device, dtype=self.dtype)
            )

        self._build_datasets()

    def _to_tensor(self, arr: np.ndarray, requires_grad: bool = False) -> torch.Tensor:
        return torch.tensor(
            arr, device=self.device, dtype=self.dtype, requires_grad=requires_grad
        )

    def _build_datasets(self) -> None:
        cfg = self.cfg
        w = cfg.wall

        # 1. Evaluation grid (nt, nx) for exact comparison & snapshots
        self.eval_x = np.linspace(0.0, w.L, cfg.eval_nx, dtype=np.float64)
        self.eval_t = np.linspace(0.0, w.t_max, cfg.eval_nt, dtype=np.float64)
        X_ev, T_ev = np.meshgrid(self.eval_x, self.eval_t)  # shape (nt, nx)
        self._exact_grid = constant_flux_exact(
            X_ev, T_ev, alpha=w.alpha, k=w.k, q0=w.q0, L=w.L, T0=w.T0, n_terms=200
        )

        x_ev_in = X_ev.ravel() / w.L if cfg.normalized else X_ev.ravel()
        t_ev_in = T_ev.ravel() / w.t_max if cfg.normalized else T_ev.ravel()
        self.eval_inputs = self._to_tensor(np.column_stack([x_ev_in, t_ev_in]))

        # 2. Fixed spatial sensor locations across temporal readings (matches paper Sec. 4)
        x_lo, x_hi = cfg.sensor_x_range
        sensor_xs = np.linspace(x_lo, x_hi, cfg.num_sensor_x, dtype=np.float64)
        sensor_ts = np.linspace(30.0, w.t_max, cfg.num_sensor_t, dtype=np.float64)
        SX, ST = np.meshgrid(sensor_xs, sensor_ts)
        sx_flat = SX.ravel()
        st_flat = ST.ravel()

        t_exact_sensors = constant_flux_exact(
            sx_flat, st_flat, alpha=w.alpha, k=w.k, q0=w.q0, L=w.L, T0=w.T0, n_terms=200
        )
        if cfg.noise_level_pct > 0.0:
            # Gaussian noise scaled by local temperature std (standard PINN benchmark)
            # Paper Fig. 4 shows ~10% relative Gaussian noise on measurements
            sigma = (cfg.noise_level_pct / 100.0) * np.std(t_exact_sensors)
            noise = self.rng.normal(0.0, sigma, size=t_exact_sensors.shape)
            t_obs_sensors = t_exact_sensors + noise
        else:
            t_obs_sensors = t_exact_sensors.copy()

        self._sensor_x_phys = sx_flat
        self._sensor_t_phys = st_flat
        self._sensor_exact = t_exact_sensors
        self._sensor_obs = t_obs_sensors

        if cfg.normalized:
            self.x_data = self._to_tensor((sx_flat / w.L)[:, None])
            self.t_data = self._to_tensor((st_flat / w.t_max)[:, None])
            self.T_data = self._to_tensor((t_obs_sensors / cfg.T_ref)[:, None])
        else:
            self.x_data = self._to_tensor(sx_flat[:, None])
            self.t_data = self._to_tensor(st_flat[:, None])
            self.T_data = self._to_tensor(t_obs_sensors[:, None])

        # 3. Interior PDE collocation points (Latin-like stratified uniform)
        xc = self.rng.uniform(0.0, w.L, size=(cfg.num_collocation, 1))
        tc = self.rng.uniform(0.01 * w.t_max, w.t_max, size=(cfg.num_collocation, 1))
        if cfg.normalized:
            xc = xc / w.L
            tc = tc / w.t_max
        self.x_col = self._to_tensor(xc, requires_grad=True)
        self.t_col = self._to_tensor(tc, requires_grad=True)

        # 4. Left & Right boundary points (t > 0)
        tb = np.linspace(0.01 * w.t_max, w.t_max, cfg.num_bc_points, dtype=np.float64)[:, None]
        if cfg.normalized:
            tb = tb / w.t_max
            x_lbc = np.zeros_like(tb)
            x_rbc = np.ones_like(tb)
        else:
            x_lbc = np.zeros_like(tb)
            x_rbc = np.full_like(tb, w.L)
        self.x_lbc = self._to_tensor(x_lbc, requires_grad=True)
        self.t_lbc = self._to_tensor(tb)
        self.x_rbc = self._to_tensor(x_rbc, requires_grad=True)
        self.t_rbc = self._to_tensor(tb)

        # 5. Initial condition points (t = 0)
        xic = np.linspace(0.0, w.L, cfg.num_ic_points, dtype=np.float64)[:, None]
        if cfg.normalized:
            xic = xic / w.L
        self.x_ic = self._to_tensor(xic)
        self.t_ic = self._to_tensor(np.zeros_like(xic))

    def parameters(self) -> Iterable[nn.Parameter]:
        yield from self.net.parameters()
        yield self.p_alpha
        yield self.p_qw

    def current_inverse_params(self) -> dict[str, float]:
        w = self.cfg.wall
        if self.cfg.normalized:
            alpha_phys = float(self.p_alpha.detach().cpu()) * (w.L**2) / w.t_max
            qw_phys = float(self.p_qw.detach().cpu()) * (w.k * self.cfg.T_ref) / w.L
        else:
            alpha_phys = float(self.p_alpha.detach().cpu())
            qw_phys = float(self.p_qw.detach().cpu())
        return {"alpha": alpha_phys, "q_w": qw_phys}

    def compute_losses(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        w = cfg.wall

        # Data loss
        T_pred_data = self.net(torch.cat([self.x_data, self.t_data], dim=1))
        loss_data = torch.mean((T_pred_data - self.T_data) ** 2)

        # Governing PDE loss: dT/dt - alpha * d2T/dx2 = 0 (or dimensionless Fo_max)
        T_col = self.net(torch.cat([self.x_col, self.t_col], dim=1))
        ones_col = torch.ones_like(T_col)
        dT_dt = torch.autograd.grad(
            T_col, self.t_col, grad_outputs=ones_col, create_graph=True
        )[0]
        dT_dx = torch.autograd.grad(
            T_col, self.x_col, grad_outputs=ones_col, create_graph=True
        )[0]
        d2T_dx2 = torch.autograd.grad(
            dT_dx, self.x_col, grad_outputs=torch.ones_like(dT_dx), create_graph=True
        )[0]
        f_pde = dT_dt - self.p_alpha * d2T_dx2
        loss_pde = torch.mean(f_pde**2)

        # Left Neumann BC: dT/dx|_{x=0} + q_w / k = 0 (or dimensionless q_hat)
        T_lbc = self.net(torch.cat([self.x_lbc, self.t_lbc], dim=1))
        dT_dx_lbc = torch.autograd.grad(
            T_lbc, self.x_lbc, grad_outputs=torch.ones_like(T_lbc), create_graph=True
        )[0]
        if cfg.normalized:
            f_lbc = dT_dx_lbc + self.p_qw
        else:
            f_lbc = dT_dx_lbc + self.p_qw / w.k
        loss_lbc = torch.mean(f_lbc**2)

        comps: dict[str, torch.Tensor] = {
            "data": loss_data,
            "pde": loss_pde,
            "lbc": loss_lbc,
        }
        total = cfg.w_data * loss_data + cfg.w_pde * loss_pde + cfg.w_lbc * loss_lbc

        # Optional Right Neumann BC (adiabatic dT/dx|_{x=L} = 0)
        if cfg.w_rbc > 0.0:
            T_rbc = self.net(torch.cat([self.x_rbc, self.t_rbc], dim=1))
            dT_dx_rbc = torch.autograd.grad(
                T_rbc, self.x_rbc, grad_outputs=torch.ones_like(T_rbc), create_graph=True
            )[0]
            loss_rbc = torch.mean(dT_dx_rbc**2)
            comps["rbc"] = loss_rbc
            total = total + cfg.w_rbc * loss_rbc

        # Optional Initial Condition T(x, 0) = 0
        if cfg.w_ic > 0.0:
            T_ic = self.net(torch.cat([self.x_ic, self.t_ic], dim=1))
            loss_ic = torch.mean(T_ic**2)
            comps["ic"] = loss_ic
            total = total + cfg.w_ic * loss_ic

        return total, comps

    @torch.no_grad()
    def predict_eval_grid(self) -> np.ndarray:
        pred = self.net(self.eval_inputs).detach().cpu().numpy().reshape(
            self.cfg.eval_nt, self.cfg.eval_nx
        )
        if self.cfg.normalized:
            pred = pred * self.cfg.T_ref
        return pred

    def exact_eval_grid(self) -> np.ndarray:
        return self._exact_grid

    def build_bundle(self, result: TrainResult, optimizer_schedule: str) -> ExperimentBundle:
        cfg = self.cfg
        w = cfg.wall
        final_params = self.current_inverse_params()

        alpha_err = abs(final_params["alpha"] - w.alpha) / abs(w.alpha) * 100.0
        qw_err = abs(final_params["q_w"] - w.q0) / abs(w.q0) * 100.0

        inverse_specs = [
            InverseParamSpec(
                name="alpha",
                symbol=r"\alpha",
                label="Thermal Diffusivity",
                unit="m²/s",
                true_value=w.alpha,
                initial_value=cfg.init_alpha,
                final_value=final_params["alpha"],
                relative_error_pct=round(alpha_err, 4),
                paper_value=cfg.paper_alpha,
                history=result.param_history["alpha"],
            ),
            InverseParamSpec(
                name="q_w",
                symbol="q_w",
                label="Left Wall Heat Flux",
                unit="W/m²",
                true_value=w.q0,
                initial_value=cfg.init_q_w,
                final_value=final_params["q_w"],
                relative_error_pct=round(qw_err, 4),
                paper_value=cfg.paper_q_w,
                history=result.param_history["q_w"],
            ),
        ]

        # Subsample sensor dataset to at most 400 points for compact JSON scatter plots
        n_total_sensors = self._sensor_x_phys.size
        stride = max(1, n_total_sensors // 400)
        sensor_ds = SensorDataset(
            noise_level_pct=cfg.noise_level_pct,
            region_label=cfg.sensor_region_label,
            spatial_range=cfg.sensor_x_range,
            num_points=int(n_total_sensors),
            coords={
                "x": [round(float(v), 4) for v in self._sensor_x_phys[::stride]],
                "t": [round(float(v), 2) for v in self._sensor_t_phys[::stride]],
            },
            observed=[round(float(v), 4) for v in self._sensor_obs[::stride]],
            exact=[round(float(v), 4) for v in self._sensor_exact[::stride]],
        )

        axes = [
            AxisSpec(
                name="t",
                label="Time",
                unit="s",
                min=0.0,
                max=w.t_max,
                size=cfg.eval_nt,
                values=[round(float(v), 3) for v in self.eval_t],
            ),
            AxisSpec(
                name="x",
                label="Location",
                unit="m",
                min=0.0,
                max=w.L,
                size=cfg.eval_nx,
                values=[round(float(v), 4) for v in self.eval_x],
            ),
        ]

        loss_weights = {
            "data": cfg.w_data,
            "pde": cfg.w_pde,
            "lbc": cfg.w_lbc,
        }
        if cfg.w_rbc > 0:
            loss_weights["rbc"] = cfg.w_rbc
        if cfg.w_ic > 0:
            loss_weights["ic"] = cfg.w_ic

        training = TrainingSummary(
            device=device_description(self.device),
            dtype=str(self.dtype).replace("torch.", ""),
            seed=cfg.seed,
            network_layers=self.net.layer_sizes,
            activation=cfg.activation,
            normalized=cfg.normalized,
            optimizer_schedule=optimizer_schedule,
            total_steps=result.total_steps,
            total_wall_sec=result.total_wall_sec,
            final_l2_relative_error=round(result.final_l2_relative_error, 6),
            final_max_abs_error=round(result.final_max_abs_error, 4),
            final_rmse=round(result.final_rmse, 4),
            loss_weights=loss_weights,
        )

        binary_layout = FieldBinaryLayout(
            filename="fields.bin",
            dtype="float32",
            endianness="little",
            total_floats=result.binary_builder.total_floats,
            exact_slice=result.exact_slice_idx,  # type: ignore[arg-type]
            snapshots=result.snapshots,
        )

        return ExperimentBundle(
            module_id=MODULE_META["module_id"],
            experiment_id=cfg.experiment_id,
            title=cfg.title,
            subtitle=cfg.subtitle,
            description=cfg.description,
            tags=cfg.tags,
            axes=axes,
            field=FieldSpec(name="T", label="Temperature", unit="°C"),
            training=training,
            inverse_params=inverse_specs,
            history=result.history,
            sensors=sensor_ds,
            binary=binary_layout,
            extra={
                "material": "Aluminum",
                "k_W_per_mK": w.k,
                "L_m": w.L,
                "T0_C": w.T0,
            },
        )
