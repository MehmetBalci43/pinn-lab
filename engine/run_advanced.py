"""Run advanced research modules:
1. Dual-Network continuous sinusoidal q_w(t) + Adaptive Gradient-Norm Weighting (M01)
2. Live in-browser trained MLP weights export (M01)
3. Module 02: 2D Unsteady Heat Diffusion Inverse PINN (M02)
"""

from pathlib import Path
from pinn_lab.modules.m01_heat_1d.dual_net import run_dual_net_sinusoidal
from pinn_lab.modules.m01_heat_1d.export_live_weights import export_live_mlp_weights
from pinn_lab.modules.m02_heat_2d.model import run_module_02_heat_2d


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "web" / "public" / "experiments"

    print("\n=== 1/3 :: Live Browser MLP Weights (M01) ===", flush=True)
    export_live_mlp_weights(root / "m01_heat_1d" / "live_mlp_weights.json")

    print("\n=== 2/3 :: Dual-Network Continuous Sinusoidal q_w(t) + Adaptive λ (M01) ===", flush=True)
    run_dual_net_sinusoidal(root / "m01_heat_1d" / "dual_net_sinusoidal.json")

    print("\n=== 3/3 :: Module 02 — 2D Unsteady Heat Diffusion Inverse PINN ===", flush=True)
    run_module_02_heat_2d(root / "m02_heat_2d")


if __name__ == "__main__":
    main()
