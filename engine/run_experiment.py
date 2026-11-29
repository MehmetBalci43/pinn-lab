"""CLI entrypoint to run PINN Lab modules and export frontend-ready experiment bundles.

Examples:
    uv run python run_experiment.py --module m01_heat_1d
    uv run python run_experiment.py --module m01_heat_1d --presets clean_adam_lbfgs noisy10_adam_lbfgs
    uv run python run_experiment.py --module m01_heat_1d --fast
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pinn_lab.modules.m01_heat_1d.experiments import run_module_01


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "web" / "public" / "experiments"


def main() -> None:
    parser = argparse.ArgumentParser(description="PINN Lab Experiment Runner")
    parser.add_argument(
        "--module",
        default="m01_heat_1d",
        choices=["m01_heat_1d"],
        help="Research module ID to execute",
    )
    parser.add_argument(
        "--presets",
        nargs="*",
        default=None,
        help="Optional subset of preset names to run (default: all presets)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Compute device: cpu | auto | cuda | xpu (cpu recommended for 1D float64 L-BFGS)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for experiment bundles & manifest.json",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use shorter training schedule for quick smoke testing",
    )

    args = parser.parse_args()

    if args.module == "m01_heat_1d":
        run_module_01(
            output_root=args.output,
            preset_names=args.presets,
            device=args.device,
            fast=args.fast,
        )


if __name__ == "__main__":
    main()
