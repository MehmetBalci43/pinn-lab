"""CLI entrypoint to run PINN Lab modules and export frontend-ready experiment bundles.

Examples:
    uv run python run_experiment.py --module m01_heat_1d
    uv run python run_experiment.py --module m01_dual_net
    uv run python run_experiment.py --module m01_live_mlp
    uv run python run_experiment.py --module m02_heat_2d
    uv run python run_experiment.py --module all_advanced
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pinn_lab.modules.m01_heat_1d.dual_net import run_dual_net_sinusoidal
from pinn_lab.modules.m01_heat_1d.experiments import run_module_01
from pinn_lab.modules.m01_heat_1d.export_live_weights import export_live_mlp_weights
from pinn_lab.modules.m02_heat_2d.model import run_module_02_heat_2d


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "experiments"


def main() -> None:
    parser = argparse.ArgumentParser(description="PINN Lab Experiment Runner")
    parser.add_argument(
        "--module",
        default="m01_heat_1d",
        choices=["m01_heat_1d", "m01_dual_net", "m01_live_mlp", "m02_heat_2d", "all_advanced"],
        help="Research module ID to execute",
    )
    parser.add_argument("--presets", nargs="*", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fast", action="store_true")

    args = parser.parse_args()

    if args.module == "m01_heat_1d":
        run_module_01(
            output_root=args.output,
            preset_names=args.presets,
            device=args.device,
            fast=args.fast,
        )
    elif args.module == "m01_dual_net":
        run_dual_net_sinusoidal(args.output / "m01_heat_1d" / "dual_net_sinusoidal.json")
    elif args.module == "m01_live_mlp":
        export_live_mlp_weights(args.output / "m01_heat_1d" / "live_mlp_weights.json")
    elif args.module == "m02_heat_2d":
        run_module_02_heat_2d(args.output / "m02_heat_2d")
    elif args.module == "all_advanced":
        print("\n>>> [1/3] Exporting Live Browser MLP Weights <<<", flush=True)
        export_live_mlp_weights(args.output / "m01_heat_1d" / "live_mlp_weights.json")
        print("\n>>> [2/3] Training Dual-Network Continuous q_w(t) + Adaptive Lambda <<<", flush=True)
        run_dual_net_sinusoidal(args.output / "m01_heat_1d" / "dual_net_sinusoidal.json")
        print("\n>>> [3/3] Training Module 02: 2D Heat Diffusion Inverse PINN <<<", flush=True)
        run_module_02_heat_2d(args.output / "m02_heat_2d")


if __name__ == "__main__":
    main()
