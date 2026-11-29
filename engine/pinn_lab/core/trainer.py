"""Generic two-stage (Adam + L-BFGS) PINN trainer with snapshot recording."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np
import torch

from .exporter import BinaryFieldBuilder
from .problem import PINNProblem
from .schema import LossHistory, SnapshotEntry


@dataclass
class TrainConfig:
    """Hyperparameters for the two-stage Adam -> L-BFGS training schedule."""

    adam_steps: int = 4000
    adam_lr: float = 2e-3
    adam_lr_min: float = 2e-4
    lbfgs_steps: int = 800
    lbfgs_lr: float = 1.0
    lbfgs_history_size: int = 50
    log_every: int = 50
    num_snapshots: int = 40
    print_every: int = 500


@dataclass
class TrainResult:
    """Artifacts collected during a training run."""

    history: LossHistory
    param_history: dict[str, list[float]]
    snapshots: list[SnapshotEntry]
    binary_builder: BinaryFieldBuilder
    exact_slice_idx: object  # BinaryBufferSlice
    total_steps: int
    total_wall_sec: float
    final_l2_relative_error: float
    final_max_abs_error: float
    final_rmse: float


def _build_snapshot_schedule(total_steps: int, num_snapshots: int) -> set[int]:
    """Generate snapshot step indices denser early on and evenly spaced later."""
    if total_steps <= 0 or num_snapshots <= 1:
        return {0, max(total_steps, 0)}
    # Combine log-spaced early steps + linear steps so epoch player looks smooth everywhere
    n_log = max(2, num_snapshots // 2)
    n_lin = max(2, num_snapshots - n_log)
    log_pts = np.geomspace(1, max(2, total_steps), num=n_log).astype(int)
    lin_pts = np.linspace(0, total_steps, num=n_lin).astype(int)
    steps = set(int(s) for s in np.concatenate([[0], log_pts, lin_pts, [total_steps]]))
    return steps


class PINNTrainer:
    """Runs Adam followed by optional L-BFGS on any `PINNProblem`."""

    def __init__(self, problem: PINNProblem, config: TrainConfig) -> None:
        self.problem = problem
        self.config = config

    def train(self, label: str = "") -> TrainResult:
        cfg = self.config
        exact = np.asarray(self.problem.exact_eval_grid(), dtype=np.float64)
        exact_norm = float(np.linalg.norm(exact)) + 1e-12

        builder = BinaryFieldBuilder()
        exact_slice = builder.append(exact)

        steps_log: list[int] = []
        phase_log: list[str] = []
        elapsed_log: list[float] = []
        total_loss_log: list[float] = []
        comp_logs: dict[str, list[float]] = {}
        param_logs: dict[str, list[float]] = {
            k: [] for k in self.problem.current_inverse_params().keys()
        }
        snapshots: list[SnapshotEntry] = []

        total_planned = cfg.adam_steps + cfg.lbfgs_steps
        snap_schedule = _build_snapshot_schedule(total_planned, cfg.num_snapshots)

        t_start = time.perf_counter()

        def record_metrics(step: int, phase: str, total_val: float, comps: dict[str, float]) -> None:
            elapsed = time.perf_counter() - t_start
            steps_log.append(step)
            phase_log.append(phase)
            elapsed_log.append(round(elapsed, 3))
            total_loss_log.append(float(total_val))
            for k, v in comps.items():
                comp_logs.setdefault(k, []).append(float(v))
            cur_params = self.problem.current_inverse_params()
            for k, v in cur_params.items():
                param_logs.setdefault(k, []).append(float(v))

        def record_snapshot(step: int, phase: str, total_val: float) -> tuple[float, float, float]:
            pred = np.asarray(self.problem.predict_eval_grid(), dtype=np.float64)
            diff = np.abs(pred - exact)
            l2_rel = float(np.linalg.norm(diff) / exact_norm)
            max_abs = float(np.max(diff))
            rmse = float(np.sqrt(np.mean(diff**2)))
            pred_slice = builder.append(pred)
            snapshots.append(
                SnapshotEntry(
                    step=step,
                    phase=phase,  # type: ignore[arg-type]
                    elapsed_sec=round(time.perf_counter() - t_start, 3),
                    loss_total=float(total_val),
                    l2_relative_error=l2_rel,
                    max_abs_error=max_abs,
                    params=self.problem.current_inverse_params(),
                    pred_slice=pred_slice,
                )
            )
            return l2_rel, max_abs, rmse

        # Initial (step 0) recording before any optimization
        with torch.enable_grad():
            loss0, comps0 = self.problem.compute_losses()
        comps0_f = {k: float(v.detach().cpu()) for k, v in comps0.items()}
        record_metrics(0, "adam", float(loss0.detach().cpu()), comps0_f)
        record_snapshot(0, "adam", float(loss0.detach().cpu()))

        # --- Stage 1: Adam ---
        params = list(self.problem.parameters())
        global_step = 0
        last_loss = float(loss0.detach().cpu())
        last_comps = comps0_f

        if cfg.adam_steps > 0:
            optimizer = torch.optim.Adam(params, lr=cfg.adam_lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, cfg.adam_steps), eta_min=cfg.adam_lr_min
            )

            for step in range(1, cfg.adam_steps + 1):
                global_step = step
                optimizer.zero_grad(set_to_none=True)
                total_loss, comps = self.problem.compute_losses()
                total_loss.backward()
                optimizer.step()
                scheduler.step()

                last_loss = float(total_loss.detach().cpu())
                if (
                    step % cfg.log_every == 0
                    or step == cfg.adam_steps
                    or step in snap_schedule
                ):
                    last_comps = {k: float(v.detach().cpu()) for k, v in comps.items()}
                    record_metrics(global_step, "adam", last_loss, last_comps)

                if step in snap_schedule:
                    record_snapshot(global_step, "adam", last_loss)

                if cfg.print_every > 0 and (step % cfg.print_every == 0 or step == cfg.adam_steps):
                    p_str = ", ".join(
                        f"{k}={v:.4g}" for k, v in self.problem.current_inverse_params().items()
                    )
                    print(
                        f"[{label}] Adam {step}/{cfg.adam_steps} | loss={last_loss:.3e} | {p_str}",
                        flush=True,
                    )

        # --- Stage 2: L-BFGS ---
        if cfg.lbfgs_steps > 0:
            chunk_iter = 20
            num_chunks = max(1, (cfg.lbfgs_steps + chunk_iter - 1) // chunk_iter)
            lbfgs = torch.optim.LBFGS(
                params,
                lr=cfg.lbfgs_lr,
                max_iter=chunk_iter,
                max_eval=int(chunk_iter * 1.5),
                history_size=cfg.lbfgs_history_size,
                tolerance_grad=1e-9,
                tolerance_change=1e-12,
                line_search_fn="strong_wolfe",
            )
            snap_every_chunk = max(1, num_chunks // max(1, cfg.num_snapshots // 3))

            for chunk_idx in range(1, num_chunks + 1):
                global_step = cfg.adam_steps + min(chunk_idx * chunk_iter, cfg.lbfgs_steps)
                closure_state: dict[str, object] = {}

                def closure() -> torch.Tensor:
                    lbfgs.zero_grad(set_to_none=True)
                    loss_val, comps_val = self.problem.compute_losses()
                    loss_val.backward()
                    closure_state["loss"] = float(loss_val.detach().cpu())
                    closure_state["comps"] = {
                        k: float(v.detach().cpu()) for k, v in comps_val.items()
                    }
                    return loss_val

                lbfgs.step(closure)
                last_loss = float(closure_state["loss"])  # type: ignore[arg-type]
                last_comps = closure_state["comps"]  # type: ignore[assignment]

                record_metrics(global_step, "lbfgs", last_loss, last_comps)

                if chunk_idx % snap_every_chunk == 0 or chunk_idx == num_chunks:
                    if not snapshots or snapshots[-1].step != global_step:
                        record_snapshot(global_step, "lbfgs", last_loss)

                if cfg.print_every > 0 and (chunk_idx % max(1, num_chunks // 5) == 0 or chunk_idx == num_chunks):
                    p_str = ", ".join(
                        f"{k}={v:.4g}" for k, v in self.problem.current_inverse_params().items()
                    )
                    print(
                        f"[{label}] L-BFGS {min(chunk_idx * chunk_iter, cfg.lbfgs_steps)}/{cfg.lbfgs_steps} | loss={last_loss:.3e} | {p_str}",
                        flush=True,
                    )

        # Ensure final snapshot is recorded
        if not snapshots or snapshots[-1].step != global_step:
            final_l2, final_max, final_rmse = record_snapshot(
                global_step, "lbfgs" if cfg.lbfgs_steps > 0 else "adam", last_loss
            )
        else:
            pred = np.asarray(self.problem.predict_eval_grid(), dtype=np.float64)
            diff = np.abs(pred - exact)
            final_l2 = float(np.linalg.norm(diff) / exact_norm)
            final_max = float(np.max(diff))
            final_rmse = float(np.sqrt(np.mean(diff**2)))

        total_wall = round(time.perf_counter() - t_start, 3)

        history = LossHistory(
            steps=steps_log,
            phase=phase_log,  # type: ignore[arg-type]
            elapsed_sec=elapsed_log,
            total=total_loss_log,
            components=comp_logs,
        )

        return TrainResult(
            history=history,
            param_history=param_logs,
            snapshots=snapshots,
            binary_builder=builder,
            exact_slice_idx=exact_slice,
            total_steps=global_step,
            total_wall_sec=total_wall,
            final_l2_relative_error=final_l2,
            final_max_abs_error=final_max,
            final_rmse=final_rmse,
        )
