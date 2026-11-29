"""Curated experiment presets for Module 01: Billah et al. (2023)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pinn_lab.core.exporter import export_experiment_bundle, update_manifest
from pinn_lab.core.schema import ExperimentBundle
from pinn_lab.core.trainer import PINNTrainer, TrainConfig
from .model import Heat1DConfig, Heat1DInverseProblem, MODULE_META


@dataclass(frozen=True)
class ExperimentPreset:
    config: Heat1DConfig
    train: TrainConfig
    schedule_label: str


def get_presets(device: str = "cpu", fast: bool = False) -> dict[str, ExperimentPreset]:
    """Return all curated Module 01 experiment presets.

    Args:
        device: Compute device ('cpu', 'cuda', 'xpu', 'auto').
        fast: If True, uses shorter step counts for quick smoke tests.
    """
    adam_n = 600 if fast else 2000
    lbfgs_n = 100 if fast else 800
    adam_only_n = 700 if fast else 2800
    num_snaps = 20 if fast else 42

    presets: dict[str, ExperimentPreset] = {
        "clean_adam_lbfgs": ExperimentPreset(
            config=Heat1DConfig(
                experiment_id="clean_adam_lbfgs",
                title="0% Noise — Adam + L-BFGS (Normalized)",
                subtitle="Flagship inverse recovery of α and q_w with Fourier non-dimensionalization",
                description=(
                    "Dimensionless 1D heat PINN trained on 2,200 noise-free interior sensor "
                    "readings (20 fixed locations × 110 timestamps) using Adam warmup followed "
                    "by L-BFGS refinement. Reproduces Billah et al. (2023) Table 1 in seconds "
                    "instead of 3M raw Adam iterations."
                ),
                tags={
                    "noise_pct": 0,
                    "optimizer": "Adam + L-BFGS",
                    "normalized": True,
                    "sensor_zone": "full",
                },
                noise_level_pct=0.0,
                normalized=True,
                device=device,
                dtype="float64",
                paper_alpha=9.895e-5,
                paper_q_w=9989.0,
            ),
            train=TrainConfig(
                adam_steps=adam_n,
                adam_lr=2e-3,
                adam_lr_min=2e-4,
                lbfgs_steps=lbfgs_n,
                log_every=50,
                num_snapshots=num_snaps,
                print_every=500,
            ),
            schedule_label=f"Adam ({adam_n}) + L-BFGS ({lbfgs_n})",
        ),
        "noisy10_adam_lbfgs": ExperimentPreset(
            config=Heat1DConfig(
                experiment_id="noisy10_adam_lbfgs",
                title="10% Gaussian Noise — Adam + L-BFGS",
                subtitle="Inverse parameter robustness under heavy experimental measurement noise",
                description=(
                    "Same dimensionless Adam + L-BFGS setup trained on 2,200 interior readings "
                    "corrupted with 10% Gaussian noise. Demonstrates how PDE & Neumann BC "
                    "regularization filters out noise and locks onto true α and q_w."
                ),
                tags={
                    "noise_pct": 10,
                    "optimizer": "Adam + L-BFGS",
                    "normalized": True,
                    "sensor_zone": "full",
                },
                noise_level_pct=10.0,
                normalized=True,
                device=device,
                dtype="float64",
                paper_alpha=9.854e-5,
                paper_q_w=9968.0,
            ),
            train=TrainConfig(
                adam_steps=adam_n,
                adam_lr=2e-3,
                adam_lr_min=2e-4,
                lbfgs_steps=lbfgs_n,
                log_every=50,
                num_snapshots=num_snaps,
                print_every=500,
            ),
            schedule_label=f"Adam ({adam_n}) + L-BFGS ({lbfgs_n})",
        ),
        "clean_adam_only": ExperimentPreset(
            config=Heat1DConfig(
                experiment_id="clean_adam_only",
                title="0% Noise — Pure Adam (Normalized)",
                subtitle="First-order optimizer comparison at equal total step budget",
                description=(
                    "Normalized 1D heat PINN trained exclusively with Adam (no L-BFGS) for the "
                    "same total step budget. Highlights the sharper late-stage convergence "
                    "provided by second-order L-BFGS curvature updates."
                ),
                tags={
                    "noise_pct": 0,
                    "optimizer": "Adam only",
                    "normalized": True,
                    "sensor_zone": "full",
                },
                noise_level_pct=0.0,
                normalized=True,
                device=device,
                dtype="float64",
                paper_alpha=9.895e-5,
                paper_q_w=9989.0,
            ),
            train=TrainConfig(
                adam_steps=adam_only_n,
                adam_lr=2e-3,
                adam_lr_min=1e-4,
                lbfgs_steps=0,
                log_every=50,
                num_snapshots=num_snaps,
                print_every=600,
            ),
            schedule_label=f"Adam ({adam_only_n})",
        ),
        "unnormalized_adam": ExperimentPreset(
            config=Heat1DConfig(
                experiment_id="unnormalized_adam",
                title="Unnormalized Raw Baseline — Pure Adam",
                subtitle="Why raw coordinates (t ∈ [0, 3600], q_w ~ 10⁴) needed 3M iterations in the paper",
                description=(
                    "Direct replication of the unnormalized raw-unit formulation (x in [0,1], "
                    "t in [0,3600], α ~ 10⁻⁴, q_w ~ 10⁴) trained with Adam (lr=1e-3). "
                    "Demonstrates tanh saturation and severe multi-scale gradient stiffness."
                ),
                tags={
                    "noise_pct": 0,
                    "optimizer": "Adam only",
                    "normalized": False,
                    "sensor_zone": "full",
                },
                noise_level_pct=0.0,
                normalized=False,
                w_rbc=0.0,
                w_ic=0.0,
                device=device,
                dtype="float64",
                paper_alpha=9.895e-5,
                paper_q_w=9989.0,
            ),
            train=TrainConfig(
                adam_steps=adam_only_n,
                adam_lr=1e-3,
                adam_lr_min=1e-3,
                lbfgs_steps=0,
                log_every=50,
                num_snapshots=num_snaps,
                print_every=600,
            ),
            schedule_label=f"Adam ({adam_only_n}, raw units)",
        ),
        "sensor_stress_right_half": ExperimentPreset(
            config=Heat1DConfig(
                experiment_id="sensor_stress_right_half",
                title="Sensor Stress Test — Right Half Only [0.5m, 1.0m]",
                subtitle="Reconstructing inaccessible left boundary flux from remote sensors only",
                description=(
                    "All 20 temperature sensors are restricted to the insulated right half of "
                    "the aluminum wall (x ∈ [0.5 m, 1.0 m]). Physics losses (PDE + Dual Neumann "
                    "BCs + IC) propagate information back to x = 0 to infer the hidden heat flux q_w."
                ),
                tags={
                    "noise_pct": 0,
                    "optimizer": "Adam + L-BFGS",
                    "normalized": True,
                    "sensor_zone": "right_half",
                },
                noise_level_pct=0.0,
                normalized=True,
                sensor_x_range=(0.50, 0.98),
                sensor_region_label="Right half only [0.50m, 0.98m]",
                w_data=10.0,
                w_pde=10.0,
                w_lbc=1.0,
                w_rbc=2.0,
                w_ic=2.0,
                device=device,
                dtype="float64",
            ),
            train=TrainConfig(
                adam_steps=adam_n,
                adam_lr=2e-3,
                adam_lr_min=2e-4,
                lbfgs_steps=lbfgs_n,
                log_every=50,
                num_snapshots=num_snaps,
                print_every=500,
            ),
            schedule_label=f"Adam ({adam_n}) + L-BFGS ({lbfgs_n})",
        ),
        "pure_nn_no_physics": ExperimentPreset(
            config=Heat1DConfig(
                experiment_id="pure_nn_no_physics",
                title="Pure NN (Physics OFF · λ_PDE = 0) — 10% Noise",
                subtitle="Standard data-only neural network overfitting noisy sensors with zero physics",
                description=(
                    "Identical MLP trained on sparse 10% noisy measurements with all physics "
                    "losses turned off (λ_PDE = λ_LBC = λ_RBC = λ_IC = 0). Without physical "
                    "regularization, the network memorizes sensor noise, diverges at x = 0, "
                    "and cannot recover α or q_w."
                ),
                tags={
                    "noise_pct": 10,
                    "optimizer": "Adam + L-BFGS (Data Only)",
                    "normalized": True,
                    "physics": False,
                    "sensor_zone": "interior",
                },
                noise_level_pct=10.0,
                normalized=True,
                sensor_x_range=(0.12, 0.92),
                sensor_region_label="Interior sensors [0.12m, 0.92m]",
                num_sensor_x=10,
                num_sensor_t=25,
                w_data=10.0,
                w_pde=0.0,
                w_lbc=0.0,
                w_rbc=0.0,
                w_ic=0.0,
                device=device,
                dtype="float64",
            ),
            train=TrainConfig(
                adam_steps=adam_n,
                adam_lr=3e-3,
                adam_lr_min=3e-4,
                lbfgs_steps=lbfgs_n,
                log_every=50,
                num_snapshots=num_snaps,
                print_every=500,
            ),
            schedule_label=f"Adam ({adam_n}) + L-BFGS ({lbfgs_n}, Data Only)",
        ),
    }
    return presets


def run_module_01(
    output_root: Path,
    preset_names: list[str] | None = None,
    device: str = "cpu",
    fast: bool = False,
) -> list[ExperimentBundle]:
    """Run selected (or all) Module 01 presets and export UI bundles + manifest."""
    presets = get_presets(device=device, fast=fast)
    selected = list(presets.keys()) if not preset_names else preset_names

    exported: list[ExperimentBundle] = []
    for name in selected:
        if name not in presets:
            raise ValueError(f"Unknown preset '{name}'. Available: {list(presets.keys())}")
        preset = presets[name]
        print(f"\n=== Running Module 01 :: {preset.config.title} ===", flush=True)
        problem = Heat1DInverseProblem(preset.config)
        trainer = PINNTrainer(problem, preset.train)
        result = trainer.train(label=name)

        bundle = problem.build_bundle(result, optimizer_schedule=preset.schedule_label)
        json_path, bin_path = export_experiment_bundle(
            output_root=output_root,
            bundle=bundle,
            binary_builder=result.binary_builder,
        )
        exported.append(bundle)

        p_summary = ", ".join(
            f"{p.name}={p.final_value:.4g} (err {p.relative_error_pct:.2f}%)"
            for p in bundle.inverse_params
        )
        print(
            f"  -> Done in {bundle.training.total_wall_sec:.1f}s | "
            f"L2_rel={bundle.training.final_l2_relative_error:.4f} | "
            f"max_err={bundle.training.final_max_abs_error:.3f}°C | {p_summary}",
            flush=True,
        )
        print(
            f"  -> Exported: {json_path.name} ({json_path.stat().st_size / 1024:.1f} KB), "
            f"{bin_path.name} ({bin_path.stat().st_size / 1024:.1f} KB)",
            flush=True,
        )

    manifest_path = update_manifest(output_root, MODULE_META, exported)
    print(f"\nUpdated manifest: {manifest_path}", flush=True)
    return exported
